//! Remote devices: the GPUs (or CPU) of another machine, reached over TCP through llama.cpp's
//! RPC backend. One machine serves its devices with [`serve_remote_devices`]; a model loaded
//! elsewhere puts some of its layers there through [`crate::ModelParams::remote_devices`].
//!
//! The RPC protocol has no authentication or encryption: use it on a trusted network only.
//! llama.cpp ends the process when an established connection fails (a remote machine that goes
//! away mid-generation), so [`add_remote_devices`] checks that the remote answers before
//! registering it, which turns the common failures (wrong address, nothing listening, a version
//! mismatch, a remote busy with another host) into errors.

use std::ffi::{CString, c_char, c_void};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use offgrid_sys as sys;

use crate::backend::{cstr_to_string, ensure_init, is_remote, setup_lock};
use crate::{Error, Result};

// From ggml-rpc.h / ggml-rpc.cpp / transport.h of the bundled llama.cpp.
const RPC_CMD_HELLO: u8 = 14;
const RPC_PROTO_MAJOR: u8 = 8;
const RPC_PROTO_MINOR: u8 = 0;
const RPC_CONN_CAPS_SIZE: usize = 24;
/// `rpc_msg_hello_rsp`: major, minor, patch, padding, conn_caps.
const HELLO_RSP_SIZE: usize = 4 + RPC_CONN_CAPS_SIZE;

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

type AddServerFn = unsafe extern "C" fn(endpoint: *const c_char) -> sys::ggml_backend_reg_t;
type StartServerFn = unsafe extern "C" fn(
    endpoint: *const c_char,
    cache_dir: *const c_char,
    n_threads: usize,
    n_devices: usize,
    devices: *mut sys::ggml_backend_dev_t,
);

/// Endpoints registered in this process and the names of their devices (`RPC0`, `RPC1`, ...).
static REMOTES: Mutex<Vec<(String, Vec<String>)>> = Mutex::new(Vec::new());

/// A function of the RPC backend (a runtime-loaded module in portable builds).
fn rpc_fn(name: &str) -> Result<*mut c_void> {
    ensure_init();
    let reg = unsafe { sys::ggml_backend_reg_by_name(c"RPC".as_ptr()) };
    if reg.is_null() {
        return Err(Error::Remote("this build has no RPC backend (enable the `rpc` feature)".into()));
    }
    let c_name = CString::new(name).expect("no NUL");
    let f = unsafe { sys::ggml_backend_reg_get_proc_address(reg, c_name.as_ptr()) };
    if f.is_null() {
        return Err(Error::Remote(format!("the RPC backend lacks {name}")));
    }
    Ok(f)
}

/// Connect to the devices served at `endpoint` (`host:port`) and register them with llama.cpp.
/// Returns their device names (as in [`crate::devices`]). Registering the same endpoint again
/// returns the same names.
pub fn add_remote_devices(endpoint: &str) -> Result<Vec<String>> {
    let endpoint = endpoint.trim();
    let mut remotes = REMOTES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, names)) = remotes.iter().find(|(e, _)| e == endpoint) {
        return Ok(names.clone());
    }
    let add_server: AddServerFn = unsafe { std::mem::transmute(rpc_fn("ggml_backend_rpc_add_server")?) };
    probe(endpoint)?;
    let c_endpoint = CString::new(endpoint).map_err(|_| Error::InvalidArgument("endpoint contains NUL".into()))?;
    let names = {
        let _guard = setup_lock();
        let reg = unsafe { add_server(c_endpoint.as_ptr()) };
        if reg.is_null() {
            return Err(Error::Remote(format!("{endpoint}: the remote offers no devices")));
        }
        unsafe { sys::ggml_backend_register(reg) };
        let count = unsafe { sys::ggml_backend_reg_dev_count(reg) };
        (0..count)
            .map(|i| unsafe { cstr_to_string(sys::ggml_backend_dev_name(sys::ggml_backend_reg_dev_get(reg, i))) })
            .collect::<Vec<_>>()
    };
    log::info!(target: "offgrid", "remote devices at {endpoint}: {}", names.join(", "));
    remotes.push((endpoint.to_string(), names.clone()));
    Ok(names)
}

/// Device names of every remote registered in this process.
pub(crate) fn registered_remote_devices() -> Vec<String> {
    REMOTES.lock().unwrap_or_else(|e| e.into_inner()).iter().flat_map(|(_, names)| names.clone()).collect()
}

/// Check that an RPC server of a compatible version answers at `endpoint`: llama.cpp aborts on
/// these failures instead of returning an error. Sends the HELLO a client starts with, then
/// closes; the server goes on to accept the next connection.
fn probe(endpoint: &str) -> Result<()> {
    let fail = |what: String| Error::Remote(format!("{endpoint}: {what}"));
    if endpoint.rsplit_once(':').is_none_or(|(host, port)| host.is_empty() || port.parse::<u16>().is_err()) {
        return Err(fail("expected host:port".into()));
    }
    let addrs: Vec<_> = endpoint.to_socket_addrs().map_err(|e| fail(format!("can't resolve: {e}")))?.collect();
    let mut last_err = None;
    let mut stream = None;
    for addr in &addrs {
        match TcpStream::connect_timeout(addr, PROBE_TIMEOUT) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let mut stream = stream.ok_or_else(|| {
        fail(format!("can't connect: {}", last_err.map_or_else(|| "no address".to_string(), |e| e.to_string())))
    })?;
    let _ = stream.set_read_timeout(Some(PROBE_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PROBE_TIMEOUT));

    // cmd (u8), input size (u64), rpc_msg_hello_req (no transport capabilities).
    let mut hello = vec![RPC_CMD_HELLO];
    hello.extend_from_slice(&(RPC_CONN_CAPS_SIZE as u64).to_le_bytes());
    hello.extend_from_slice(&[0; RPC_CONN_CAPS_SIZE]);
    stream.write_all(&hello).map_err(|e| fail(format!("send failed: {e}")))?;

    let no_answer = |e: std::io::Error| {
        fail(format!("no answer ({e}): not a remote device server, a different version, or busy serving another host"))
    };
    let mut size = [0u8; 8];
    stream.read_exact(&mut size).map_err(no_answer)?;
    if u64::from_le_bytes(size) != HELLO_RSP_SIZE as u64 {
        return Err(fail("unexpected answer: not a compatible remote device server".into()));
    }
    let mut rsp = [0u8; HELLO_RSP_SIZE];
    stream.read_exact(&mut rsp).map_err(no_answer)?;
    let (major, minor, patch) = (rsp[0], rsp[1], rsp[2]);
    if major != RPC_PROTO_MAJOR || minor > RPC_PROTO_MINOR {
        return Err(fail(format!(
            "remote uses RPC protocol {major}.{minor}.{patch}, this build {RPC_PROTO_MAJOR}.{RPC_PROTO_MINOR}: \
             run the same offgrid version on both machines"
        )));
    }
    Ok(())
}

/// Options for [`serve_remote_devices`].
#[derive(Debug, Clone, Default)]
pub struct RemoteServeParams {
    /// Devices to offer, by name (see [`crate::devices`]). Empty: every GPU, or the CPU if
    /// there is none.
    pub devices: Vec<String>,
    /// Keep received weights here, so later loads of the same model skip sending them.
    pub cache_dir: Option<std::path::PathBuf>,
    /// CPU threads, when the CPU is served. 0 = all cores.
    pub n_threads: usize,
}

/// Serve this machine's devices to other machines at `endpoint` (`host:port`; `0.0.0.0:port`
/// for every interface). Serves one host at a time and never returns unless it fails to start.
pub fn serve_remote_devices(endpoint: &str, params: &RemoteServeParams) -> Result<()> {
    let start_server: StartServerFn = unsafe { std::mem::transmute(rpc_fn("ggml_backend_rpc_start_server")?) };
    let mut devices = Vec::new();
    {
        let _guard = setup_lock();
        let count = unsafe { sys::ggml_backend_dev_count() };
        let all: Vec<_> =
            (0..count).map(|i| unsafe { sys::ggml_backend_dev_get(i) }).filter(|d| !d.is_null()).collect();
        let name = |d: sys::ggml_backend_dev_t| unsafe { cstr_to_string(sys::ggml_backend_dev_name(d)) };
        let kind = |d: sys::ggml_backend_dev_t| unsafe { sys::ggml_backend_dev_type(d) };
        if params.devices.is_empty() {
            devices.extend(all.iter().copied().filter(|&d| {
                let k = kind(d);
                !is_remote(d)
                    && k != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU
                    && k != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_ACCEL
            }));
            if devices.is_empty() {
                devices.extend(
                    all.iter().copied().filter(|&d| kind(d) == sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU),
                );
            }
        } else {
            for wanted in &params.devices {
                let dev = all
                    .iter()
                    .copied()
                    .find(|&d| name(d) == *wanted)
                    .ok_or_else(|| Error::InvalidArgument(format!("unknown device '{wanted}'")))?;
                devices.push(dev);
            }
        }
    }
    if devices.is_empty() {
        return Err(Error::Remote("no devices to serve".into()));
    }
    let c_endpoint = CString::new(endpoint).map_err(|_| Error::InvalidArgument("endpoint contains NUL".into()))?;
    let c_cache = params
        .cache_dir
        .as_deref()
        .map(|p: &Path| {
            std::fs::create_dir_all(p).map_err(|e| Error::Remote(format!("cache dir {}: {e}", p.display())))?;
            CString::new(p.to_string_lossy().as_bytes())
                .map_err(|_| Error::InvalidArgument("cache dir contains NUL".into()))
        })
        .transpose()?;
    let n_threads = if params.n_threads == 0 { crate::chat::default_threads() as usize } else { params.n_threads };
    unsafe {
        start_server(
            c_endpoint.as_ptr(),
            c_cache.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            n_threads,
            devices.len(),
            devices.as_mut_ptr(),
        )
    };
    Err(Error::Remote(format!("serving at {endpoint} failed (address in use or not available?)")))
}
