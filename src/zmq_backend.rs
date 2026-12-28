// SPDX-License-Identifier: MIT OR Apache-2.0

//! ZMQ SUB backend — reads binary compute data packets from the remote IPC socket.
//!
//! Requires feature `zmq`.
//!
//! This is the **binary readout** surface: `[i64 tick][N × f32 LE]`. Structured
//! [`crate::IpcMessage`] JSON is a separate surface implemented by
//! [`crate::zmq_message`]. REST (`corpus_ipc_server`, feature `server`) is the
//! third surface and speaks neither framing. This backend does not implement
//! [`crate::HybridFlowBackend`].
//!
//! # Concurrency
//!
//! libzmq sockets are not thread-safe ([`zmq(7)`](http://api.zeromq.org/4-3:zmq)
//! *Thread safety*). The `zmq` 0.10 crate therefore implements `Send` for
//! [`zmq::Socket`] and leaves it `!Sync`. This backend never re-asserts `Sync`
//! on the raw socket. Instead:
//!
//! - **Move (`Send`)**: [`ZmqIpcBackend`] (and its SUB socket) may be moved to
//!   another thread. libzmq allows that migration across a memory barrier;
//!   transferring ownership of this struct provides one.
//! - **Share (`Sync`)**: the public type is `Sync` only because the socket is
//!   stored in a [`Mutex`]. `zmq::Socket` methods are `&self`, which is
//!   interior mutability at the C layer — they must not run concurrently.
//!   Recv and `reset`'s close path take the mutex. Create/connect run on the
//!   initializing thread before the socket is stored. Drop of the backend
//!   closes via exclusive ownership of the struct.
//! - **`&mut self` cache boundary**: `initialize`, `process_batch`, and `reset`
//!   still take `&mut self` for the readout cache and initialized flag.
//!   Shared `&ZmqIpcBackend` may call [`IpcBackend::save_state`] and
//!   [`IpcBackend::get_spike_states`] concurrently with each other, but not
//!   with a `&mut self` call (ordinary Rust aliasing). The REST server wraps
//!   a backend in `Arc<Mutex<Box<dyn IpcBackend>>>`.
//! - **Context**: every socket in this crate uses one process-wide libzmq
//!   context. libzmq 4.3.4 segfaults in the command mailbox when several
//!   contexts call `zmq_connect` concurrently.
//! - **Initialize**: creates, subscribes, and connects the SUB socket on the
//!   calling thread, then stores it under the mutex. Idempotent after success.
//! - **Process**: drains non-blocking `recv` calls (`zmq::DONTWAIT`) under the
//!   mutex until `EAGAIN` or the 64-message / 5 ms budget, then returns the
//!   newest valid readout received. On the first error the drain stops,
//!   retaining any valid readout already received before returning the error.
//! - **Drop / reset**: `reset` drops the socket under the mutex. `Drop` of
//!   the backend closes it through exclusive ownership (`zmq::Socket`'s
//!   `Drop` calls `zmq_close`).
//! - **Peer monitoring**: a dedicated reader consumes libzmq monitor events
//!   even while callers are idle. Teardown unregisters the writer before
//!   signaling and joining the reader.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::zmq_context::shared_context;
use crate::zmq_readout::{max_readout_float_limit, parse_readout_packet};
use crate::{BackendError, IpcBackend};

/// Default ZeroMQ IPC endpoint for receiving compute data packets.
/// Can be overridden via environment variable `CORPUS_IPC_ZMQ_READOUT_IPC`.
const DEFAULT_READOUT_IPC: &str = "ipc:///tmp/corpus_ipc_readout.ipc";

/// Exclusive owner of a libzmq socket.
///
/// Inherits `Send` + `!Sync` from [`zmq::Socket`] (`zmq` 0.10 implements
/// `Send` and does not implement `Sync`). Socket operations on this wrapper
/// take `&mut self` so callers cannot invoke recv through a shared reference
/// without first obtaining exclusive access (the backend's [`Mutex`]).
struct ExclusiveSocket {
    socket: zmq::Socket,
    max_floats: usize,
    monitor: Option<PeerMonitor>,
}

#[derive(Default)]
struct PeerMonitorState {
    readiness: AtomicU8,
    stop: AtomicBool,
}

const PEER_STARTING: u8 = 0;
const PEER_CONNECTED: u8 = 1;
const PEER_READY: u8 = 2;
const PEER_DISCONNECTED: u8 = 3;
const PEER_RECONNECTING: u8 = 4;

struct PeerMonitor {
    state: Arc<PeerMonitorState>,
    reader: JoinHandle<()>,
}

impl Drop for ExclusiveSocket {
    fn drop(&mut self) {
        if let Some(monitor) = self.monitor.take() {
            // Keep draining while unregister waits for libzmq's monitor lock.
            // The writer may hold that lock while sending to the reader.
            // SAFETY: this live socket is exclusively owned. A null endpoint
            // unregisters its monitor without taking ownership of the socket.
            unsafe {
                zmq_sys::zmq_socket_monitor(self.socket.as_mut_ptr(), std::ptr::null(), 0);
            }
            monitor.state.stop.store(true, Ordering::Relaxed);
            let _ = monitor.reader.join();
        }
    }
}

fn monitor_peer(context: &zmq::Context, socket: &zmq::Socket) -> Result<PeerMonitor, BackendError> {
    fn setup_error(error: zmq::Error) -> BackendError {
        BackendError::InitializationError(format!("ZMQ readout monitor: {error}"))
    }
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let endpoint = format!(
        "inproc://corpus-readout-monitor-{}",
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let monitor = context.socket(zmq::PAIR).map_err(setup_error)?;
    monitor.set_linger(0).map_err(setup_error)?;
    // Wake periodically so teardown can join an idle reader.
    monitor.set_rcvtimeo(25).map_err(setup_error)?;
    let events = zmq::SocketEvent::CONNECTED.to_raw()
        | zmq::SocketEvent::HANDSHAKE_SUCCEEDED.to_raw()
        | zmq::SocketEvent::DISCONNECTED.to_raw();
    socket
        .monitor(&endpoint, i32::from(events))
        .map_err(setup_error)?;
    monitor.connect(&endpoint).map_err(setup_error)?;
    let state = Arc::new(PeerMonitorState::default());
    let reader_state = Arc::clone(&state);
    let reader = thread::Builder::new()
        .name("corpus-readout-monitor".into())
        .spawn(move || read_peer_events(monitor, &reader_state))
        .map_err(|error| {
            BackendError::InitializationError(format!("ZMQ monitor reader: {error}"))
        })?;
    Ok(PeerMonitor { state, reader })
}

fn read_peer_events(monitor: zmq::Socket, state: &PeerMonitorState) {
    while !state.stop.load(Ordering::Relaxed) {
        let parts = match monitor.recv_multipart(0) {
            Ok(parts) => parts,
            Err(zmq::Error::EAGAIN | zmq::Error::EINTR) => continue,
            Err(_) => break,
        };
        let Some([first, second, ..]) = parts.first().map(Vec::as_slice) else {
            continue;
        };
        let readiness = peer_event_readiness(u16::from_ne_bytes([*first, *second]));
        update_peer_readiness(&state.readiness, readiness);
    }
    state.readiness.store(PEER_DISCONNECTED, Ordering::Relaxed);
}

fn update_peer_readiness(state: &AtomicU8, event: u8) {
    if event == PEER_CONNECTED {
        // A reconnect can leave frames from the previous peer queued. Only a
        // handshake event can establish readiness on this socket again.
        let current = state.load(Ordering::Relaxed);
        let next = match current {
            PEER_STARTING => PEER_CONNECTED,
            PEER_DISCONNECTED => PEER_RECONNECTING,
            // Preserve a readout that arrived ahead of the first CONNECTED event.
            _ => return,
        };
        let _ = state.compare_exchange(current, next, Ordering::Relaxed, Ordering::Relaxed);
    } else {
        state.store(event, Ordering::Relaxed);
    }
}

fn peer_event_readiness(event: u16) -> u8 {
    match zmq::SocketEvent::from_raw(event) {
        zmq::SocketEvent::CONNECTED => PEER_CONNECTED,
        zmq::SocketEvent::HANDSHAKE_SUCCEEDED => PEER_READY,
        _ => PEER_DISCONNECTED,
    }
}

const READOUT_RCVHWM: i32 = 16;
/// Match the structured subscriber's bound on extra multipart frames.
const MULTIPART_DRAIN_LIMIT: usize = 8;
/// Cap on non-blocking recv iterations per `process_batch` so a saturated
/// publisher cannot pin the backend mutex forever waiting for EAGAIN.
const RECEIVE_DRAIN_MAX_MESSAGES: u32 = 64; // >= READOUT_RCVHWM*4; keep const-friendly
/// Soft wall-clock budget for the same drain (parse time included).
const RECEIVE_DRAIN_MAX_DURATION: Duration = Duration::from_millis(5);

fn readout_max_bytes(max_floats: usize) -> Result<i64, BackendError> {
    i64::try_from(max_floats)
        .ok()
        .and_then(|n| n.checked_mul(4))
        .and_then(|bytes| bytes.checked_add(8))
        .ok_or_else(|| {
            BackendError::InitializationError("readout limit exceeds ZMQ_MAXMSGSIZE range".into())
        })
}

fn validate_handshake_limit(endpoint: &str, max_floats: usize) -> Result<(), BackendError> {
    let uses_wire_protocol = endpoint.starts_with("ipc://") || endpoint.starts_with("tcp://");
    if uses_wire_protocol && max_floats < 5 {
        return Err(BackendError::InitializationError(
            "ZMQ readout limit must be at least 5 floats for IPC or TCP handshakes".into(),
        ));
    }
    Ok(())
}

/// Default initial reconnect interval (`ZMQ_RECONNECT_IVL`), in milliseconds.
/// Matches the libzmq default of 100 ms and is applied explicitly so the
/// value is documented and overrideable via [`ENV_RECONNECT_IVL_MS`].
pub const DEFAULT_RECONNECT_IVL_MS: i32 = 100;
/// Default maximum reconnect interval (`ZMQ_RECONNECT_IVL_MAX`), in
/// milliseconds. libzmq's default of `0` disables exponential backoff;
/// this crate instead caps backoff at a finite 5 s so a long-down publisher
/// does not pin reconnect attempts at the initial interval.
pub const DEFAULT_RECONNECT_IVL_MAX_MS: i32 = 5_000;
/// Environment variable overriding [`DEFAULT_RECONNECT_IVL_MS`]
/// (`ZMQ_RECONNECT_IVL`). Positive milliseconds only; a missing,
/// unparseable, or non-positive value falls back to the default.
pub const ENV_RECONNECT_IVL_MS: &str = "CORPUS_IPC_ZMQ_RECONNECT_IVL_MS";
/// Environment variable overriding [`DEFAULT_RECONNECT_IVL_MAX_MS`]
/// (`ZMQ_RECONNECT_IVL_MAX`). Positive milliseconds only; a missing,
/// unparseable, or non-positive value falls back to the default.
pub const ENV_RECONNECT_IVL_MAX_MS: &str = "CORPUS_IPC_ZMQ_RECONNECT_IVL_MAX_MS";

/// Resolved `ZMQ_RECONNECT_IVL`/`ZMQ_RECONNECT_IVL_MAX` (milliseconds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReconnectConfig {
    ivl_ms: i32,
    ivl_max_ms: i32,
}

fn parse_positive_ms(raw: Option<String>, default: i32) -> i32 {
    raw.and_then(|raw| raw.parse::<i32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn env_i32_or(name: &str, default: i32) -> i32 {
    parse_positive_ms(std::env::var(name).ok(), default)
}

fn reconnect_config_from_env() -> ReconnectConfig {
    ReconnectConfig {
        ivl_ms: env_i32_or(ENV_RECONNECT_IVL_MS, DEFAULT_RECONNECT_IVL_MS),
        ivl_max_ms: env_i32_or(ENV_RECONNECT_IVL_MAX_MS, DEFAULT_RECONNECT_IVL_MAX_MS),
    }
}

impl ExclusiveSocket {
    fn record_readout(&self) {
        if let Some(monitor) = &self.monitor {
            let readiness = &monitor.state.readiness;
            let _ = readiness.compare_exchange(
                PEER_STARTING,
                PEER_READY,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            let _ = readiness.compare_exchange(
                PEER_CONNECTED,
                PEER_READY,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    fn peer_available(&self) -> bool {
        let Some(monitor) = &self.monitor else {
            return true;
        };
        let readiness = &monitor.state.readiness;
        // Legacy ZMTP does not emit HANDSHAKE_SUCCEEDED. A pending frame
        // establishes readiness on the first connection only.
        if readiness.load(Ordering::Relaxed) == PEER_CONNECTED
            && self
                .socket
                .get_events()
                .is_ok_and(|events| events.contains(zmq::POLLIN))
        {
            let _ = readiness.compare_exchange(
                PEER_CONNECTED,
                PEER_READY,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        readiness.load(Ordering::Relaxed) == PEER_READY
    }

    fn recv_dontwait(&mut self) -> zmq::Result<zmq::Message> {
        self.socket.recv_msg(zmq::DONTWAIT)
    }

    /// Only a confirmed final part makes it safe to reuse this socket.
    fn drain_multipart(&mut self) -> bool {
        for _ in 0..MULTIPART_DRAIN_LIMIT {
            match self.recv_dontwait() {
                Ok(part) if part.get_more() => continue,
                Ok(_) => return true,
                Err(_) => return false,
            }
        }
        false
    }
}

/// Deprecated compatibility name for [`ZmqIpcBackend`].
#[deprecated(since = "0.1.0", note = "renamed to ZmqIpcBackend")]
pub type ZmqRuntimeBackend = ZmqIpcBackend;

/// Generic IPC backend — subscribes to the remote compute's ZMQ PUB socket and
/// returns the latest compute readout available on each call. The SUB socket
/// has a receive high-water mark of 16 packets. `process_batch` drains the
/// socket until `EAGAIN`, the 64-message / 5 ms budget, or the first error.
/// The cache retains the last valid packet even when the call returns an error. Use
/// [`ZmqIpcBackend::skipped_readouts`] to observe valid packets superseded by
/// that latest-value policy. Drops performed internally by libzmq at the HWM
/// are silent and therefore cannot be included in the counter.
///
/// Implements [`IpcBackend`]. This backend is a binary readout subscriber, not
/// a [`crate::HybridFlowBackend`]: it does not send or receive structured
/// `SpikeBatch` / `TraceBatch` messages.
///
/// # Concurrency
///
/// `ZmqIpcBackend` is `Send` + `Sync` so it can satisfy [`IpcBackend`]:
///
/// | Operation | Thread contract |
/// | --- | --- |
/// | Move to another thread | Supported. libzmq permits socket migration across a memory barrier; `Send` of this owned value is that barrier. |
/// | Share `&ZmqIpcBackend` | Allowed (`Sync`). Recv and `reset` close are serialized by an internal `Mutex`. Raw `zmq::Socket` is **not** `Sync` and is never shared. |
/// | `initialize` | `&mut self`. Creates, subscribes, and connects the SUB socket on the calling thread, then stores it under the mutex. Idempotent after success. |
/// | `process_batch` | `&mut self`. Drains non-blocking recv calls under the mutex; `EAGAIN` returns the newest valid readout or the cache. |
/// | `save_state` / `get_spike_states` | `&self`. Do not touch the socket. |
/// | `reset` | `&mut self`. Drops the SUB socket under the mutex. |
/// | `Drop` | Closes the socket through exclusive ownership of the backend (`zmq_close`). |
///
/// Concurrent `process_batch` still requires an outer lock (as
/// `corpus_ipc_server` does) because the trait method takes `&mut self`.
/// The inner mutex exists so this type can be `Sync` without an `unsafe impl
/// Sync` on the libzmq socket.
///
/// # Wire format
/// The packet consists of an 8-byte header followed by a variable number of
/// 4-byte floating-point values.
///
/// ```text
/// [0..8]   tick     i64 LE      monotonic tick counter
/// [8..]    readout  N×f32 LE    lobe outputs
/// ```
///
/// An **88-byte** frame is **tick + 20 floats** (not auto-split into 16 readouts
/// plus 4 neuromodulator scores). Historical producers that appended four
/// modulator scalars after sixteen readouts produce the same length as a valid
/// 20-float readout; this backend does not infer or strip that layout. Typed
/// neuromodulator extraction belongs to explicit higher-level parsing (see
/// [`crate::NeuromodulatorSnapshot`] JSON/`from_scores` ingress, not SUB auto-detection).
///
/// ## Bounds
///
/// At initialization the SUB resolves the float limit (default
/// [`DEFAULT_MAX_READOUT_FLOATS`](crate::zmq_readout::DEFAULT_MAX_READOUT_FLOATS),
/// override via [`ENV_MAX_READOUT_FLOATS`](crate::zmq_readout::ENV_MAX_READOUT_FLOATS)).
/// Before connecting it sets `ZMQ_MAXMSGSIZE` to `8 + 4 * max_floats` bytes.
/// The cap must also fit the publisher's ZMTP handshake. With the bundled
/// libzmq PUB over IPC, allow at least five floats even for smaller readouts.
/// IPC and TCP initialization rejects smaller limits.
/// [`parse_readout_packet`] uses the same limit for the socket's lifetime,
/// including automatic reconnects. Call `reset()` then `initialize()` to
/// pick up an environment change.
///
/// On IPC and TCP the bundled libzmq 4.3.4 rejects oversized frames before
/// delivery and ends the session. This produces no `process_batch` error or
/// malformed count. After correcting the publisher, call `reset()` then
/// `initialize()` to reconnect.
///
/// A readout must be a single frame. The SUB rejects a multipart message
/// once and discards up to eight extra parts. If it cannot reach the end,
/// it closes the socket to prevent a tail from becoming a readout. Call
/// `initialize()` to resume.
///
/// ## Reconnect and close behavior
///
/// The SUB socket is configured with `ZMQ_RECONNECT_IVL` /
/// `ZMQ_RECONNECT_IVL_MAX` (defaults [`DEFAULT_RECONNECT_IVL_MS`] and
/// [`DEFAULT_RECONNECT_IVL_MAX_MS`], overridable via [`ENV_RECONNECT_IVL_MS`]
/// and [`ENV_RECONNECT_IVL_MAX_MS`]) *before* `connect`. Recovery after the
/// publisher starts late, stops, or restarts at the same endpoint is handled
/// entirely by libzmq's reconnect state machine — including re-sending the
/// stored `subscribe` filter on each new connection — so there is no
/// crate-owned retry thread and `process_batch` stays non-blocking.
///
/// `reset` and `Drop` close the socket via `zmq_close` with libzmq's default
/// `ZMQ_LINGER`. A SUB socket has no outbound queue, so no unsent data can
/// wait on linger; close takes effect once in-flight wire reads drain.
pub struct ZmqIpcBackend {
    context: zmq::Context,
    /// Serialized so the backend is `Sync` without claiming `zmq::Socket: Sync`.
    sub_socket: Mutex<Option<ExclusiveSocket>>,
    initialized: bool,
    pub(crate) last_readout: Vec<f32>,
    pub tick: i64,
    skipped_readouts: u64,
    malformed_readouts: u64,
}

impl ZmqIpcBackend {
    /// Create a new uninitialized ZMQ backend.
    ///
    /// Socket and subscription are established only on the first successful
    /// `initialize` call. Safe to construct even when the `zmq` feature is
    /// enabled but the external publisher is not yet running.
    pub fn new() -> Self {
        Self {
            context: shared_context(),
            sub_socket: Mutex::new(None),
            initialized: false,
            last_readout: Vec::new(),
            tick: 0,
            skipped_readouts: 0,
            malformed_readouts: 0,
        }
    }

    /// Tick of the last valid packet applied to the cache.
    ///
    /// Can advance even if `process_batch` encounters an error later in the drain.
    /// Useful for consumers that want to observe freshness without side effects.
    pub fn tick(&self) -> i64 {
        self.tick
    }

    /// Number of valid queued readouts discarded in favor of a newer readout.
    ///
    /// This is a lower bound on transport loss: libzmq silently drops packets
    /// when the receive HWM is exceeded, before this backend can count them.
    pub fn skipped_readouts(&self) -> u64 {
        self.skipped_readouts
    }

    /// Number of malformed messages rejected by the backend. Each multipart
    /// counts once. Frames dropped by libzmq before delivery are invisible.
    pub fn malformed_readouts(&self) -> u64 {
        self.malformed_readouts
    }

    fn lock_sub_socket(&self) -> MutexGuard<'_, Option<ExclusiveSocket>> {
        self.sub_socket
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Create, subscribe, connect, then store the SUB socket under the mutex.
    ///
    /// Socket construction and `connect` run on the calling thread *before*
    /// the value is stored. Only the store takes the lock.
    fn connect_sub_with(
        &mut self,
        endpoint: &str,
        cfg: ReconnectConfig,
    ) -> Result<(), BackendError> {
        self.connect_sub_with_limit(endpoint, cfg, max_readout_float_limit())
    }

    fn connect_sub_with_limit(
        &mut self,
        endpoint: &str,
        cfg: ReconnectConfig,
        max_floats: usize,
    ) -> Result<(), BackendError> {
        validate_handshake_limit(endpoint, max_floats)?;
        let max_bytes = readout_max_bytes(max_floats)?;
        let socket = self
            .context
            .socket(zmq::SUB)
            .map_err(|e| BackendError::InitializationError(format!("ZMQ SUB socket: {e}")))?;
        socket
            .set_subscribe(b"")
            .map_err(|e| BackendError::InitializationError(format!("ZMQ subscribe: {e}")))?;
        socket
            .set_rcvhwm(READOUT_RCVHWM)
            .map_err(|e| BackendError::InitializationError(format!("ZMQ rcvhwm: {e}")))?;
        socket
            .set_maxmsgsize(max_bytes)
            .map_err(|e| BackendError::InitializationError(format!("ZMQ maxmsgsize: {e}")))?;
        // Reconnect options must be applied before `connect`: libzmq reads
        // them when establishing each connection attempt, so setting them
        // afterwards would leave the first reconnect cycle at the old values.
        socket
            .set_reconnect_ivl(cfg.ivl_ms)
            .map_err(|e| BackendError::InitializationError(format!("ZMQ reconnect_ivl: {e}")))?;
        socket.set_reconnect_ivl_max(cfg.ivl_max_ms).map_err(|e| {
            BackendError::InitializationError(format!("ZMQ reconnect_ivl_max: {e}"))
        })?;
        let monitor = if endpoint.starts_with("inproc://") {
            None
        } else {
            Some(monitor_peer(&self.context, &socket)?)
        };
        let subscriber = ExclusiveSocket {
            socket,
            max_floats,
            monitor,
        };
        subscriber.socket.connect(endpoint).map_err(|e| {
            BackendError::InitializationError(format!(
                "ZMQ connect to {endpoint}: {e} (is the IPC producer running?)"
            ))
        })?;
        *self.lock_sub_socket() = Some(subscriber);
        Ok(())
    }

    fn connect_sub(&mut self, endpoint: &str) -> Result<(), BackendError> {
        self.connect_sub_with(endpoint, reconnect_config_from_env())
    }

    /// Test helper: initialize against a caller-chosen endpoint so live tests
    /// do not share `CORPUS_IPC_ZMQ_READOUT_IPC` / the default production path.
    /// Uses short reconnect intervals (env vars are process-global and unsafe
    /// to mutate from parallel tests) so restart tests stay fast.
    #[cfg(test)]
    fn initialize_at(&mut self, endpoint: &str) -> Result<(), BackendError> {
        if self.initialized {
            return Ok(());
        }
        self.connect_sub_with(
            endpoint,
            ReconnectConfig {
                ivl_ms: 10,
                ivl_max_ms: 100,
            },
        )?;
        self.initialized = true;
        Ok(())
    }

    /// Apply one received packet using an explicit float cap.
    fn ingest_readout_packet_with_limit(
        &mut self,
        buf: &[u8],
        max_floats: usize,
    ) -> Result<(), BackendError> {
        let (tick, readout) = parse_readout_packet(buf, max_floats)?;
        self.tick = tick;
        self.last_readout.clear();
        self.last_readout.extend_from_slice(&readout);
        Ok(())
    }

    /// Apply one received packet using the configured environment float cap.
    fn ingest_readout_packet(&mut self, buf: &[u8]) -> Result<(), BackendError> {
        self.ingest_readout_packet_with_limit(buf, max_readout_float_limit())
    }

    fn drain_budget_exhausted(received: u32, started: Instant) -> bool {
        if received >= RECEIVE_DRAIN_MAX_MESSAGES {
            return true;
        }
        if received == 0 {
            return false;
        }
        started.elapsed() >= RECEIVE_DRAIN_MAX_DURATION
    }

    fn try_recv_readout_packet(&mut self) -> Result<Option<(i64, Vec<f32>)>, BackendError> {
        let mut guard = self
            .sub_socket
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let socket = guard.as_mut().ok_or_else(|| {
            BackendError::CommunicationError("SUB socket not connected".to_string())
        })?;
        let frame = match socket.recv_dontwait() {
            Ok(frame) => frame,
            Err(zmq::Error::EAGAIN) => return Ok(None),
            Err(e) => {
                return Err(BackendError::CommunicationError(format!(
                    "ZMQ recv failed: {e}"
                )));
            }
        };
        if frame.get_more() {
            let drained = socket.drain_multipart();
            if !drained {
                *guard = None;
                self.initialized = false;
            }
            drop(guard);
            self.malformed_readouts = self.malformed_readouts.saturating_add(1);
            let message = if drained {
                "ZMQ readout must be a single frame"
            } else {
                "ZMQ multipart readout drain incomplete, SUB closed, call initialize()"
            };
            return Err(BackendError::CommunicationError(message.into()));
        }
        let readout = parse_readout_packet(&frame, socket.max_floats);
        if readout.is_ok() {
            socket.record_readout();
        }
        drop(guard);
        readout.map(Some).inspect_err(|_| {
            self.malformed_readouts = self.malformed_readouts.saturating_add(1);
        })
    }

    fn receive_readout(&mut self) -> Result<Vec<f32>, BackendError> {
        let started = Instant::now();
        self.receive_readout_with_budget(|received| Self::drain_budget_exhausted(received, started))
    }

    fn receive_readout_with_budget(
        &mut self,
        exhausted: impl Fn(u32) -> bool,
    ) -> Result<Vec<f32>, BackendError> {
        let mut received = 0u32;
        while !exhausted(received) {
            let Some((tick, readout)) = self.try_recv_readout_packet()? else {
                break;
            };
            if received > 0 {
                self.skipped_readouts = self.skipped_readouts.saturating_add(1);
            }
            // Commit before the next receive can fail. Only valid packets
            // superseded within this drain count as skipped.
            self.tick = tick;
            self.last_readout = readout;
            received += 1;
        }

        Ok(self.last_readout.clone())
    }

    /// Test/conformance hook: production ingest path without a live recv.
    #[doc(hidden)]
    pub fn apply_readout_packet_for_tests(&mut self, buf: &[u8]) -> Result<(), BackendError> {
        self.ingest_readout_packet(buf)
    }

    /// Test/conformance hook: production ingest path with explicit float limit.
    #[doc(hidden)]
    pub fn apply_readout_packet_with_limit_for_tests(
        &mut self,
        buf: &[u8],
        max_floats: usize,
    ) -> Result<(), BackendError> {
        self.ingest_readout_packet_with_limit(buf, max_floats)
    }

    /// Test/conformance hook: observe `(tick, readout cache)` without recv.
    #[doc(hidden)]
    pub fn readout_cache_snapshot_for_tests(&self) -> (i64, Vec<f32>) {
        (self.tick, self.last_readout.clone())
    }
}

impl Default for ZmqIpcBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcBackend for ZmqIpcBackend {
    fn is_initialized(&self) -> bool {
        self.initialized
            && self
                .lock_sub_socket()
                .as_ref()
                .is_some_and(ExclusiveSocket::peer_available)
    }

    /// Process a dynamic slice of input signals through the compute backend.
    ///
    /// For ZMQ this ignores the `inputs` (the backend is a readout subscriber)
    /// and returns the latest packet or cached value.
    ///
    /// # Errors
    /// Returns `InitializationError` if the SUB socket is not connected,
    /// `CommunicationError` for malformed framing or receive failure, and
    /// `InvalidInput` if the parser sees a readout above the float limit.
    /// The first error stops the drain. The cache and [`Self::tick`] retain
    /// the newest valid packet consumed before the error, or their previous
    /// values if none was consumed. Later queued messages remain for the next
    /// call while the socket stays open. [`Self::malformed_readouts`] counts
    /// rejected messages, excluding transport failures. [`Self::skipped_readouts`]
    /// counts only valid packets superseded by another valid packet in this drain.
    fn process_batch(&mut self, _inputs: &[f32]) -> Result<Vec<f32>, BackendError> {
        if !self.initialized {
            return Err(BackendError::InitializationError(
                "ZmqIpcBackend not initialized — call initialize() first".to_string(),
            ));
        }
        self.receive_readout()
    }

    /// Initialise the ZMQ SUB socket and connect to the readout endpoint.
    ///
    /// Endpoint may be overridden by `CORPUS_IPC_ZMQ_READOUT_IPC`; reconnect
    /// intervals by [`ENV_RECONNECT_IVL_MS`] / [`ENV_RECONNECT_IVL_MAX_MS`].
    ///
    /// Idempotent: second call is a no-op once connected.
    ///
    /// To switch to a different endpoint at runtime (e.g. after changing the
    /// `CORPUS_IPC_ZMQ_READOUT_IPC` env var), call `reset()` first to clear
    /// the initialized flag and drop the current socket, then call `initialize()`
    /// again. Without `reset()`, a second `initialize()` is a no-op.
    fn initialize(&mut self, _model_path: Option<&str>) -> Result<(), BackendError> {
        if self.initialized {
            return Ok(());
        }
        let endpoint = std::env::var("CORPUS_IPC_ZMQ_READOUT_IPC")
            .unwrap_or_else(|_| DEFAULT_READOUT_IPC.to_string());
        self.connect_sub(&endpoint)?;
        self.initialized = true;
        println!("[zmq-ipc] Connected to IPC producer at {}", endpoint);
        Ok(())
    }

    /// Persist current model state (delegated to remote if supported).
    /// Current ZMQ implementation is read-only; this is a no-op.
    fn save_state(&self, _model_path: &str) -> Result<(), BackendError> {
        // State lives in the external compute process; this is a no-op.
        Ok(())
    }

    /// Derive spike states from the last readout vector.
    ///
    /// Values > 0.5 are treated as spiked (true). This is an approximation
    /// since the ZMQ readout is a scalar activation vector, not explicit spikes.
    /// (RustBackend returns an always-empty Vec because it is stateless.)
    fn get_spike_states(&self) -> Vec<bool> {
        self.last_readout.iter().map(|&v| v > 0.5).collect()
    }

    /// Reset cached readout state. Does not affect the remote process.
    ///
    /// As a side effect, clears the `initialized` flag and drops the current
    /// SUB socket (if any) under the socket mutex; the drop runs `zmq_close`
    /// with libzmq's default `ZMQ_LINGER` (no outbound queue exists on SUB,
    /// so nothing blocks on unsent data). This allows a subsequent call to
    /// `initialize()` to re-establish the connection (e.g. after changing
    /// `CORPUS_IPC_ZMQ_READOUT_IPC` at runtime). This is the explicit path
    /// for endpoint changes or forced manual recovery — automatic recovery
    /// from publisher restarts is libzmq's reconnect behavior instead.
    fn reset(&mut self) -> Result<(), BackendError> {
        self.last_readout.clear();
        self.tick = 0;
        self.skipped_readouts = 0;
        self.malformed_readouts = 0;
        self.initialized = false;
        *self.lock_sub_socket() = None;
        println!("[zmq-ipc] Readout cache reset; will re-initialize on next call");
        Ok(())
    }
}

// Compile-time record of the intended Send/Sync surface. These functions are
// never called at runtime; rustc still type-checks their bodies whenever the
// `zmq` feature is enabled.
const _: fn() = _assert_intended_send_sync_surface;

fn _assert_intended_send_sync_surface() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    fn assert_ipc_backend<T: IpcBackend>() {}

    assert_send::<zmq::Socket>();
    assert_send::<ExclusiveSocket>();
    assert_send::<ZmqIpcBackend>();
    assert_sync::<ZmqIpcBackend>();
    assert_ipc_backend::<ZmqIpcBackend>();

    // Negative assertions must name a concrete type. A generic helper like
    // `fn check<T>()` would infer `_` as `NotSyncToken` from the blanket impl
    // and never become ambiguous, even for `T: Sync`.
    let _ = <zmq::Socket as _assert_not_sync::IfSyncThenAmbiguous<_>>::witness;
    let _ = <ExclusiveSocket as _assert_not_sync::IfSyncThenAmbiguous<_>>::witness;
}

/// Overlapping-impl witness that a concrete type is not `Sync`.
///
/// If the type is `Sync`, both impls apply and turbofish `_` cannot be
/// inferred. If it is `!Sync`, only the blanket impl applies.
mod _assert_not_sync {
    pub trait IfSyncThenAmbiguous<Marker> {
        fn witness() {}
    }

    pub struct NotSyncToken;
    pub struct SyncToken;

    impl<T: ?Sized> IfSyncThenAmbiguous<NotSyncToken> for T {}
    impl<T: ?Sized + Sync> IfSyncThenAmbiguous<SyncToken> for T {}
}

// ── Packet-parsing unit tests (no live ZMQ socket needed) ────────────────

#[cfg(test)]
mod tests {

    /// Wait until `pred` holds or `timeout` elapses (ZMQ delivery is async).
    fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < timeout {
            if pred() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        pred()
    }

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use super::*;
    use crate::zmq_context::shared_context;

    fn unique_test_endpoint() -> String {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        format!(
            "ipc:///tmp/corpus_ipc_zmq_test_{}_{}.ipc",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn make_packet(tick: i64, readout: &[f32]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(8 + readout.len() * 4);
        buf.extend_from_slice(&tick.to_le_bytes());
        for v in readout {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn connected_pub_sub() -> (zmq::Socket, ZmqIpcBackend) {
        let endpoint = unique_test_endpoint();
        let context = shared_context();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind(&endpoint).unwrap();

        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&endpoint).unwrap();

        // PUB/SUB subscriptions propagate asynchronously. A warm-up loop
        // makes the burst assertions independent of the slow-joiner window.
        for _ in 0..100 {
            publisher.send(make_packet(1, &[1.0]), 0).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(2));
            backend.process_batch(&[]).unwrap();
            if backend.tick() == 1 {
                return (publisher, backend);
            }
        }
        panic!("ZMQ subscription did not become ready");
    }

    // Inproc queues sends synchronously. Wait for the subscription so the
    // entire test sequence is available before the first process_batch.
    fn queued_readouts() -> (zmq::Socket, ZmqIpcBackend) {
        let endpoint = format!("inproc://{}", unique_test_endpoint());
        let publisher = shared_context().socket(zmq::XPUB).unwrap();
        publisher.set_rcvtimeo(1000).unwrap();
        publisher.bind(&endpoint).unwrap();
        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&endpoint).unwrap();
        assert_eq!(publisher.recv_bytes(0).unwrap(), [1]);
        backend
            .ingest_readout_packet(&make_packet(1, &[1.0]))
            .unwrap();
        (publisher, backend)
    }

    #[test]
    fn network_handshake_limit_rejects_too_small_caps() {
        for endpoint in ["ipc:///tmp/readout", "tcp://127.0.0.1:1234"] {
            assert!(matches!(
                validate_handshake_limit(endpoint, 4),
                Err(BackendError::InitializationError(_))
            ));
            assert!(validate_handshake_limit(endpoint, 5).is_ok());
        }
        assert!(validate_handshake_limit("inproc://readout", 1).is_ok());
    }

    #[test]
    fn ipc_handshake_limit_boundary_with_publisher() {
        let endpoint = unique_test_endpoint();
        let publisher = shared_context().socket(zmq::XPUB).unwrap();
        publisher.set_rcvtimeo(2000).unwrap();
        publisher.bind(&endpoint).unwrap();
        let cfg = ReconnectConfig {
            ivl_ms: 10,
            ivl_max_ms: 100,
        };
        let mut backend = ZmqIpcBackend::new();
        assert!(matches!(
            backend.connect_sub_with_limit(&endpoint, cfg, 4),
            Err(BackendError::InitializationError(_))
        ));
        backend.connect_sub_with_limit(&endpoint, cfg, 5).unwrap();
        assert_eq!(publisher.recv_bytes(0).unwrap(), [1]);
        publisher.send(make_packet(5, &[1.0; 5]), 0).unwrap();
        assert!(wait_until(Duration::from_secs(2), || matches!(
            backend.try_recv_readout_packet(),
            Ok(Some((5, _)))
        )));
    }

    #[test]
    fn readout_sub_caps_wire_bytes_at_connect() {
        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&unique_test_endpoint()).unwrap();
        let guard = backend.lock_sub_socket();
        let socket = &guard.as_ref().unwrap().socket;
        assert_eq!(
            socket.get_maxmsgsize().unwrap(),
            8 + 4 * max_readout_float_limit() as i64
        );
    }

    #[test]
    fn readout_sub_closes_if_multipart_exceeds_drain_limit() {
        let (publisher, mut backend) = queued_readouts();
        publisher
            .send_multipart(vec![make_packet(9, &[9.0]); MULTIPART_DRAIN_LIMIT + 2], 0)
            .unwrap();
        assert!(matches!(
            backend.process_batch(&[]),
            Err(BackendError::CommunicationError(_))
        ));
        let socket_closed = backend.lock_sub_socket().is_none();
        assert!(matches!(
            backend.process_batch(&[]),
            Err(BackendError::InitializationError(_))
        ));
        assert_eq!(
            (
                socket_closed,
                backend.readout_cache_snapshot_for_tests(),
                backend.malformed_readouts()
            ),
            (true, (1, vec![1.0]), 1)
        );
        backend.initialize_at(&unique_test_endpoint()).unwrap();
        assert_eq!(backend.process_batch(&[]).unwrap(), vec![1.0]);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn readout_sub_rejects_unrepresentable_wire_limit() {
        let largest = (i64::MAX as usize - 8) / 4;
        assert_eq!(readout_max_bytes(largest).unwrap(), i64::MAX - 3);
        for limit in [largest + 1, usize::MAX] {
            assert!(matches!(
                readout_max_bytes(limit),
                Err(BackendError::InitializationError(_))
            ));
        }
    }

    #[test]
    fn readout_sub_rejects_multipart_and_drains_valid_looking_tails() {
        let (publisher, mut backend) = queued_readouts();
        publisher
            .send_multipart([make_packet(2, &[2.0]), make_packet(3, &[3.0])], 0)
            .unwrap();
        let result = backend.process_batch(&[]);
        assert!(matches!(result, Err(BackendError::CommunicationError(_))));
        assert_eq!(
            (
                backend.readout_cache_snapshot_for_tests(),
                backend.malformed_readouts(),
                backend.skipped_readouts()
            ),
            ((1, vec![1.0]), 1, 0)
        );
        assert_eq!(backend.process_batch(&[]).unwrap(), vec![1.0]);
        publisher.send(make_packet(4, &[4.0]), 0).unwrap();
        assert_eq!(backend.process_batch(&[]).unwrap(), vec![4.0]);
    }

    /// Send `packet` (with `tick`) until the backend observes that tick or the
    /// deadline passes. Used by reconnect tests: frames sent before a (re)bound
    /// publisher sees the subscription are dropped, so sends must repeat.
    fn publish_until_seen(
        publisher: &zmq::Socket,
        backend: &mut ZmqIpcBackend,
        tick: i64,
        timeout: Duration,
    ) -> bool {
        let packet = make_packet(tick, &[tick as f32]);
        wait_until(timeout, || {
            publisher.send(packet.clone(), 0).unwrap();
            backend.process_batch(&[]).unwrap();
            backend.tick() == tick
        })
    }

    /// A backend connected before any publisher exists recovers purely via
    /// libzmq reconnect (`ZMQ_RECONNECT_IVL`) once the publisher binds — no
    /// crate-owned retry thread and no `reset()`/`initialize()` cycle.
    #[test]
    fn late_publisher_startup_recovers_via_libzmq_reconnect() {
        let endpoint = unique_test_endpoint();
        let mut backend = ZmqIpcBackend::new();
        backend
            .initialize_at(&endpoint)
            .expect("connect is asynchronous before the publisher binds");
        assert!(!backend.is_initialized());
        assert!(
            backend.process_batch(&[]).unwrap().is_empty(),
            "no publisher yet: empty cache on EAGAIN"
        );

        let context = shared_context();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind(&endpoint).unwrap();

        let observed_handshake = wait_until(Duration::from_secs(5), || backend.is_initialized());
        assert!(
            publish_until_seen(&publisher, &mut backend, 7, Duration::from_secs(5)),
            "timed out waiting for libzmq reconnect after late publisher bind"
        );
        assert_eq!(
            (observed_handshake, backend.last_readout),
            (true, vec![7.0])
        );
    }

    /// The publisher is dropped and a fresh PUB binds the same IPC endpoint;
    /// the SUB socket reconnects and re-subscribes without a `reset()`.
    #[test]
    fn publisher_restart_on_same_ipc_endpoint_recovers() {
        let context = shared_context();
        let first = context.socket(zmq::PUB).unwrap();
        first.bind(&unique_test_endpoint()).unwrap();
        publisher_restart_on_same_endpoint_recovers(&context, first);
    }

    /// Same restart scenario over a TCP loopback endpoint. Binding PUB on
    /// port 0 lets libzmq pick the port atomically — no free-port probe that
    /// another process could claim before the bind.
    #[test]
    fn publisher_restart_on_same_tcp_endpoint_recovers() {
        let context = shared_context();
        let first = context.socket(zmq::PUB).unwrap();
        first.bind("tcp://127.0.0.1:0").unwrap();
        publisher_restart_on_same_endpoint_recovers(&context, first);
    }

    fn publisher_restart_on_same_endpoint_recovers(context: &zmq::Context, first: zmq::Socket) {
        first.set_linger(0).unwrap();
        let endpoint = first
            .get_last_endpoint()
            .unwrap()
            .expect("publisher is bound");
        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&endpoint).unwrap();

        {
            assert!(
                publish_until_seen(&first, &mut backend, 1, Duration::from_secs(5)),
                "timed out waiting for the first publisher"
            );
            drop(first);
        }
        assert!(wait_until(Duration::from_secs(5), || {
            backend.process_batch(&[]).unwrap();
            !backend.is_initialized()
        }));

        let second = context.socket(zmq::PUB).unwrap();
        // `zmq_close` tears the old binding down on a libzmq I/O thread, so a
        // TCP endpoint can briefly report EADDRINUSE; retry the rebind.
        let bound = wait_until(Duration::from_secs(5), || second.bind(&endpoint).is_ok());
        assert!(bound, "timed out rebinding {endpoint} after publisher drop");
        assert!(
            publish_until_seen(&second, &mut backend, 2, Duration::from_secs(10)),
            "timed out waiting for libzmq reconnect after publisher restart"
        );
        let available = wait_until(Duration::from_secs(5), || backend.is_initialized());
        assert_eq!((available, backend.last_readout), (true, vec![2.0]));
    }

    /// `reset()` closes the old socket and clears state; `initialize` may then
    /// connect to a replacement endpoint — the explicit manual-recovery path.
    #[test]
    fn reset_then_initialize_at_replacement_endpoint() {
        let stale_endpoint = unique_test_endpoint();
        let live_endpoint = unique_test_endpoint();
        let context = shared_context();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind(&live_endpoint).unwrap();

        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&stale_endpoint).unwrap();
        backend.reset().unwrap();
        assert_eq!(backend.readout_cache_snapshot_for_tests(), (0, vec![]));
        backend.initialize_at(&live_endpoint).unwrap();

        assert!(
            publish_until_seen(&publisher, &mut backend, 5, Duration::from_secs(5)),
            "timed out waiting for delivery on the replacement endpoint"
        );
        assert_eq!(backend.last_readout, vec![5.0]);
    }

    #[test]
    fn parse_dynamic_packet_via_production_ingest() {
        let max_cap = crate::zmq_readout::max_readout_float_limit();
        let count = max_cap.clamp(1, 20);
        let readout: Vec<f32> = (0..count).map(|i| i as f32 * 0.1).collect();
        let tick: i64 = 42_000;
        let buf = make_packet(tick, &readout);

        let mut b = ZmqIpcBackend::new();
        b.apply_readout_packet_for_tests(&buf)
            .expect("valid dynamic frame within configured limit");

        assert_eq!(b.tick, tick);
        assert_eq!(b.last_readout.len(), count);
        for (i, val) in readout.iter().enumerate().take(count) {
            assert!((b.last_readout[i] - val).abs() < 1e-5);
        }
    }

    #[test]
    fn reconnect_ms_parsing_accepts_positive_ints_only() {
        for (input, expected) in [
            (Some("250"), 250),
            (Some("1"), 1),
            (None, 100),
            (Some("nope"), 100),
            (Some("0"), 100),
            (Some("-5"), 100),
            (Some("1.5"), 100),
        ] {
            assert_eq!(
                parse_positive_ms(input.map(str::to_owned), 100),
                expected,
                "{input:?}"
            );
        }
    }

    #[test]
    fn legacy_publishers_are_ready_after_the_first_readout() {
        use std::io::Write;
        use std::net::TcpListener;

        // ZMTP 1.0 sends an empty identity as a short frame. ZMTP 2.0
        // sends a versioned PUB greeting followed by an empty identity.
        let v1 = [1, 0, 13, 0];
        let v2 = [0xff, 0, 0, 0, 0, 0, 0, 0, 1, 0x7f, 1, 1, 0, 0, 0, 12];
        for prefix in [v1.as_slice(), v2.as_slice()] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let mut backend = ZmqIpcBackend::new();
            backend
                .initialize_at(&format!("tcp://{}", listener.local_addr().unwrap()))
                .unwrap();
            let mut peer = None;
            assert!(wait_until(Duration::from_secs(2), || {
                peer = listener.accept().ok().map(|(stream, _)| stream);
                peer.is_some()
            }));
            let mut peer = peer.unwrap();
            peer.set_write_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert!(
                !backend.is_initialized(),
                "TCP connect alone must not open the gate"
            );
            peer.write_all(prefix).unwrap();
            peer.write_all(&make_packet(5, &[0.5])).unwrap();
            // Exercise both readiness entry points. The ZMTP 1.0 peer sends
            // only one frame, and a library caller drains it before checking
            // status. The ZMTP 2.0 path models the REST gate checking first.
            assert!(
                wait_until(Duration::from_secs(2), || {
                    if prefix == v1 {
                        backend.process_batch(&[]).unwrap() == [0.5]
                    } else {
                        backend.is_initialized()
                    }
                }),
                "legacy prefix {prefix:?}"
            );
            assert_eq!(backend.process_batch(&[]).unwrap(), vec![0.5]);
            assert!(
                backend.is_initialized(),
                "readiness must persist after draining the frame"
            );
            drop(peer);
            assert!(wait_until(Duration::from_secs(2), || !backend.is_initialized()));
        }
    }

    #[test]
    fn queued_legacy_readout_does_not_open_a_reconnecting_peer() {
        use std::io::Write;
        use std::net::{Shutdown, TcpListener, TcpStream};

        fn accept(listener: &TcpListener) -> TcpStream {
            let mut peer = None;
            assert!(wait_until(Duration::from_secs(3), || {
                peer = listener.accept().ok().map(|(stream, _)| stream);
                peer.is_some()
            }));
            let peer = peer.unwrap();
            peer.set_write_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            peer
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&endpoint).unwrap();
        let mut first = accept(&listener);

        // Complete a normal legacy handshake and leave a valid readout queued.
        first.write_all(&[1, 0, 13, 0]).unwrap();
        first.write_all(&make_packet(8, &[0.5])).unwrap();
        assert!(wait_until(Duration::from_secs(3), || backend.is_initialized()));
        first.shutdown(Shutdown::Both).unwrap();
        drop(first);
        assert!(wait_until(Duration::from_secs(3), || !backend.is_initialized()));

        // Accept a new transport connection without completing the handshake.
        let replacement = accept(&listener);
        assert!(wait_until(Duration::from_secs(3), || {
            let guard = backend.lock_sub_socket();
            let state = &guard.as_ref().unwrap().monitor.as_ref().unwrap().state;
            matches!(
                state.readiness.load(Ordering::Relaxed),
                PEER_CONNECTED | PEER_RECONNECTING
            )
        }));
        assert!(
            !backend.is_initialized(),
            "an old queued frame cannot make the new peer ready"
        );
        assert_eq!(backend.process_batch(&[]).unwrap(), [0.5]);
        assert!(
            !backend.is_initialized(),
            "draining the old frame cannot make the new peer ready"
        );
        drop(replacement);
    }

    #[test]
    #[allow(deprecated)]
    fn deprecated_alias_is_same_type() {
        fn same(backend: crate::ZmqRuntimeBackend) -> ZmqIpcBackend {
            backend
        }
        let _ = same(ZmqIpcBackend::new());
    }

    #[test]
    fn malformed_packet_does_not_mutate_state() {
        let mut b = ZmqIpcBackend::new();
        b.last_readout = vec![1.0, 2.0];
        b.tick = 100;

        let initial_readout = b.last_readout.clone();
        let initial_tick = b.tick;

        let bad_buf: &[u8] = &[0xDE, 0xAD, 0xBE, 0xEF, 0x00];
        let err = b
            .apply_readout_packet_for_tests(bad_buf)
            .expect_err("truncated packet must fail");
        assert!(
            matches!(err, BackendError::CommunicationError(_)),
            "malformed framing is not EAGAIN: {err:?}"
        );

        assert_eq!(b.last_readout, initial_readout);
        assert_eq!(b.tick, initial_tick);
    }

    #[test]
    fn process_batch_drains_beyond_hwm_to_newest_accepted_frame() {
        let (publisher, mut backend) = connected_pub_sub();
        let packet_count = READOUT_RCVHWM as i64 * 4;
        let skipped_before = backend.skipped_readouts();

        for tick in 2..=packet_count + 1 {
            publisher
                .send(make_packet(tick, &[tick as f32]), 0)
                .unwrap();
        }
        assert!(
            wait_until(Duration::from_millis(500), || {
                backend.process_batch(&[]).unwrap();
                backend.tick() > 1 && backend.skipped_readouts() > skipped_before
            }),
            "timed out waiting for a burst with superseded readouts"
        );
        let output = backend.last_readout.clone();
        let newest_accepted_tick = backend.tick();
        assert!(newest_accepted_tick > 1);
        assert_eq!(output, vec![newest_accepted_tick as f32]);
        assert!(backend.skipped_readouts() > 0);

        // Delivery is asynchronous, so later calls may still see frames that
        // had not reached the SUB socket during the first bounded drain.
    }

    #[test]
    fn mixed_queue_applies_valid_readout_before_reporting_garbage() {
        let (publisher, mut backend) = queued_readouts();
        publisher.send(make_packet(100, &[0.75]), 0).unwrap();
        publisher.send(&b"garbage"[..], 0).unwrap();

        assert!(matches!(
            backend.receive_readout_with_budget(|_| false),
            Err(BackendError::CommunicationError(_))
        ));
        assert_eq!(
            (
                backend.readout_cache_snapshot_for_tests(),
                backend.malformed_readouts(),
                backend.skipped_readouts()
            ),
            ((100, vec![0.75]), 1, 0)
        );
        assert_eq!(backend.process_batch(&[]).unwrap(), vec![0.75]);
    }

    #[test]
    fn malformed_frame_stops_drain_after_newest_valid_and_preserves_next_message() {
        let (publisher, mut backend) = queued_readouts();
        publisher.send(make_packet(2, &[2.0]), 0).unwrap();
        publisher.send(make_packet(3, &[3.0]), 0).unwrap();
        publisher
            .send([0xde, 0xad, 0xbe, 0xef].as_slice(), 0)
            .unwrap();
        publisher.send(make_packet(4, &[4.0]), 0).unwrap();
        assert!(matches!(
            backend.receive_readout_with_budget(|_| false),
            Err(BackendError::CommunicationError(_))
        ));
        let cached = backend.readout_cache_snapshot_for_tests();
        let next = backend.process_batch(&[]).unwrap();
        assert_eq!(
            (
                cached,
                next,
                backend.tick(),
                backend.malformed_readouts(),
                backend.skipped_readouts()
            ),
            ((3, vec![3.0]), vec![4.0], 4, 1, 1)
        );
        backend.reset().unwrap();
        assert_eq!(
            (
                backend.malformed_readouts(),
                backend.skipped_readouts(),
                backend.tick()
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn over_limit_frame_in_drained_burst_fails_closed() {
        // Inproc bypasses the wire decoder's MAXMSGSIZE check, so this
        // still exercises the parser's independent float limit.
        let (publisher, mut backend) = queued_readouts();
        let before = backend.readout_cache_snapshot_for_tests();
        let max_floats = max_readout_float_limit();
        publisher
            .send(make_packet(2, &vec![0.0; max_floats + 1]), 0)
            .unwrap();
        assert!(matches!(
            backend.process_batch(&[]),
            Err(BackendError::InvalidInput(_))
        ));
        assert_eq!(backend.readout_cache_snapshot_for_tests(), before);
        assert_eq!(backend.malformed_readouts(), 1);
    }

    #[test]
    fn process_batch_before_initialize_returns_initialization_error() {
        let mut backend = ZmqIpcBackend::new();
        let err = backend.process_batch(&[]).unwrap_err();
        assert!(matches!(err, BackendError::InitializationError(_)));
    }

    #[test]
    fn initialize_without_publisher_is_nonblocking() {
        let mut backend = ZmqIpcBackend::new();
        backend.initialize(None).unwrap();
        assert!(backend.process_batch(&[]).unwrap().is_empty());
        backend.reset().unwrap();
        assert!(matches!(
            backend.process_batch(&[]),
            Err(BackendError::InitializationError(_))
        ));
    }

    #[test]
    fn missing_sub_socket_reports_communication_error() {
        let mut backend = ZmqIpcBackend::new();
        assert!(matches!(
            backend.try_recv_readout_packet(),
            Err(BackendError::CommunicationError(_))
        ));
    }

    #[test]
    fn get_spike_states_thresholds_last_readout() {
        let (publisher, mut backend) = connected_pub_sub();
        let max_cap = crate::zmq_readout::max_readout_float_limit();
        let values: Vec<f32> = if max_cap >= 3 {
            vec![0.25, 0.75, 0.51]
        } else {
            vec![0.75]
        };
        let expected: Vec<bool> = values.iter().map(|&v| v > 0.5).collect();
        let expected_len = values.len();

        publisher.send(make_packet(9, &values), 0).unwrap();
        assert!(
            wait_until(Duration::from_millis(200), || {
                backend
                    .process_batch(&[])
                    .is_ok_and(|out| out.len() == expected_len)
            }),
            "timed out waiting for multi-channel readout"
        );
        assert_eq!(backend.get_spike_states(), expected);
    }

    #[test]
    fn receive_drain_bound_returns_under_sustained_publish_load() {
        let (publisher, mut backend) = connected_pub_sub();
        // Keep publishing until the backend has observed a flooded frame, so
        // the assertion does not depend on how many frames a loaded host
        // delivers inside a fixed sleep. Every drain, not just one, must
        // return promptly while the load is sustained.
        let running = Arc::new(AtomicBool::new(true));
        let flooder = {
            let running = Arc::clone(&running);
            std::thread::spawn(move || {
                let mut tick = 2i64;
                while running.load(Ordering::Relaxed) {
                    let _ = publisher.send(make_packet(tick, &[tick as f32]), zmq::DONTWAIT);
                    tick += 1;
                    std::thread::yield_now();
                }
            })
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut worst = Duration::ZERO;
        let mut output = Vec::new();
        // The warm-up leaves tick-1 duplicates that count as skipped, so
        // measure the backlog only from the first flooded frame onward: a
        // later drain must supersede valid frames to prove it faced a queue.
        let mut skipped_at_flood: Option<u64> = None;
        let mut backlog_drained = false;
        while !backlog_drained && Instant::now() < deadline {
            let started = Instant::now();
            output = backend.process_batch(&[]).unwrap();
            worst = worst.max(started.elapsed());
            if backend.tick() > 1 {
                let baseline = *skipped_at_flood.get_or_insert(backend.skipped_readouts());
                backlog_drained = backend.skipped_readouts() > baseline;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        running.store(false, Ordering::Relaxed);
        flooder.join().expect("flooder panicked");
        assert!(
            worst < Duration::from_millis(100),
            "bounded drain must return promptly under sustained publish load"
        );
        assert!(
            backlog_drained,
            "no drain faced a backlog of flooded frames"
        );
        assert_eq!(output.first().copied(), Some(backend.tick() as f32));
    }

    #[test]
    fn drain_budget_always_allows_first_receive_attempt() {
        let expired = Instant::now() - RECEIVE_DRAIN_MAX_DURATION;
        assert!(!ZmqIpcBackend::drain_budget_exhausted(0, expired));
        assert!(ZmqIpcBackend::drain_budget_exhausted(1, expired));
        assert!(ZmqIpcBackend::drain_budget_exhausted(
            RECEIVE_DRAIN_MAX_MESSAGES,
            Instant::now()
        ));
    }

    #[test]
    fn over_limit_packet_is_invalid_input_without_mutating_state() {
        let max = 4;
        let buf = make_packet(1, &[0.0; 5]);
        let mut b = ZmqIpcBackend::new();
        b.last_readout = vec![1.0, 2.0];
        b.tick = 100;
        let before = b.readout_cache_snapshot_for_tests();

        let err = b
            .apply_readout_packet_with_limit_for_tests(&buf, max)
            .expect_err("five floats exceeds cap of four");
        assert!(matches!(err, BackendError::InvalidInput(_)));
        assert_eq!(b.readout_cache_snapshot_for_tests(), before);
    }

    #[test]
    fn initialize_nonblocking_recv_and_drop() {
        let mut backend = ZmqIpcBackend::new();
        backend
            .initialize_at(&unique_test_endpoint())
            .expect("ZMQ connect is asynchronous; a publisher need not be bound");
        // DONTWAIT with no publisher returns EAGAIN and the empty cache.
        let out = backend.process_batch(&[1.0]).unwrap();
        assert!(out.is_empty());
        assert_eq!(backend.tick(), 0);
        drop(backend);
    }

    #[test]
    fn connected_backend_can_move_to_owner_thread() {
        let mut backend = ZmqIpcBackend::new();
        backend.initialize_at(&unique_test_endpoint()).unwrap();
        let readout = std::thread::spawn(move || {
            let out = backend.process_batch(&[]).unwrap();
            drop(backend);
            out
        })
        .join()
        .expect("owner thread panicked");
        assert!(readout.is_empty());
    }

    #[test]
    fn uninitialized_backend_can_move_then_initialize() {
        let backend = ZmqIpcBackend::new();
        let endpoint = unique_test_endpoint();
        std::thread::spawn(move || {
            let mut backend = backend;
            backend.initialize_at(&endpoint).unwrap();
            let out = backend.process_batch(&[]).unwrap();
            assert!(out.is_empty());
        })
        .join()
        .expect("owner thread panicked");
    }

    #[test]
    fn repeated_construct_initialize_process_drop() {
        for _ in 0..8 {
            let mut backend = ZmqIpcBackend::new();
            backend.initialize_at(&unique_test_endpoint()).unwrap();
            let out = backend.process_batch(&[]).unwrap();
            assert!(out.is_empty());
            backend.reset().unwrap();
            drop(backend);
        }
    }

    #[test]
    fn backend_is_usable_behind_arc_mutex() {
        let backend = Arc::new(Mutex::new(ZmqIpcBackend::new()));
        {
            let mut guard = backend.lock().unwrap();
            guard.initialize_at(&unique_test_endpoint()).unwrap();
            assert!(guard.process_batch(&[]).unwrap().is_empty());
        }
        let moved = Arc::clone(&backend);
        std::thread::spawn(move || {
            let mut guard = moved.lock().unwrap();
            assert!(guard.process_batch(&[]).unwrap().is_empty());
            guard.reset().unwrap();
        })
        .join()
        .expect("mutex owner thread panicked");
    }

    #[test]
    fn thread_safety_surface_is_the_documented_one() {
        _assert_intended_send_sync_surface();
    }
}
