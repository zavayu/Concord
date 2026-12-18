//! A single writer owns the private state directory for the lifetime of a peer.
use super::*;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    epoch: u32,
    cert: Vec<u8>,
    key: Vec<u8>,
    contacts: HashMap<String, (SocketAddr, Vec<u8>)>,
    rules: Vec<(Artifact, Sharing)>,
}
pub(super) struct Store {
    _lock: File,
    path: PathBuf,
    data: Snapshot,
}
#[cfg(windows)]
fn protect(bytes: Vec<u8>, encrypt: bool) -> Result<Vec<u8>> {
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::{Foundation::LocalFree, Security::Cryptography::*};
    let input = CRYPT_INTEGER_BLOB {
        cbData: bytes.len().try_into()?,
        pbData: bytes.as_ptr().cast_mut(),
    };
    let mut out = CRYPT_INTEGER_BLOB::default();
    // DPAPI borrows the input for this call and returns a LocalAlloc buffer.
    // Default user scope. Never permit a UI prompt from a service thread.
    unsafe {
        let ok = if encrypt {
            CryptProtectData(
                &input,
                null(),
                null(),
                null(),
                null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        } else {
            CryptUnprotectData(
                &input,
                null_mut(),
                null(),
                null(),
                null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let result = std::slice::from_raw_parts(out.pbData, out.cbData as usize).to_vec();
        LocalFree(out.pbData.cast());
        Ok(result)
    }
}
#[cfg(unix)]
fn protect(bytes: Vec<u8>, _: bool) -> Result<Vec<u8>> {
    Ok(bytes)
}
pub fn write_credentials(dir: &Path, data: Vec<u8>) -> Result<()> {
    private_dir(dir)?;
    let mut f = NamedTempFile::new_in(dir)?;
    f.write_all(&protect(data, true)?)?;
    f.as_file().sync_all()?;
    f.persist_noclobber(dir.join("service.local.bin"))?;
    Ok(())
}
pub fn read_credentials(dir: &Path) -> Result<Vec<u8>> {
    private_dir(dir)?;
    protect(fs::read(dir.join("service.local.bin"))?, false)
}
fn private_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(dir)?;
        let m = fs::symlink_metadata(dir)?;
        // geteuid has no preconditions.
        ensure(
            m.uid() == unsafe { libc::geteuid() } && m.permissions().mode() & 0o077 == 0,
            "private owner-only directory required",
        )?;
    }
    #[cfg(windows)]
    fs::create_dir_all(dir)?;
    ensure(
        fs::symlink_metadata(dir)?.is_dir(),
        "invalid state directory",
    )?;
    Ok(())
}
impl Store {
    fn open(dir: &Path) -> Result<Self> {
        private_dir(dir)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("peer.lock"))?;
        lock.try_lock().map_err(|_| "identity already in use")?;
        let path = dir.canonicalize()?.join("identity.local.bin");
        let data = if path.try_exists()? {
            let m = fs::symlink_metadata(&path)?;
            ensure(m.is_file() && m.len() <= 4 << 20, "invalid identity file")?;
            serde_json::from_slice(&protect(fs::read(&path)?, false)?)?
        } else {
            let id = tls::Identity::new()?;
            Snapshot {
                epoch: 0,
                cert: id.cert.to_vec(),
                key: id.key.secret_pkcs8_der().to_vec(),
                contacts: HashMap::new(),
                rules: vec![],
            }
        };
        let mut store = Self {
            path,
            _lock: lock,
            data,
        };
        store.data.epoch = store
            .data
            .epoch
            .checked_add(1)
            .ok_or("identity epoch exhausted")?;
        store.persist()?;
        Ok(store)
    }
    fn persist(&self) -> Result<()> {
        let dir = self.path.parent().unwrap();
        let bytes = protect(serde_json::to_vec(&self.data)?, true)?;
        ensure(bytes.len() <= 4 << 20, "peer state limit")?;
        let mut tmp = NamedTempFile::new_in(dir)?;
        tmp.write_all(&bytes)?;
        tmp.as_file().sync_all()?;
        tmp.persist(&self.path)?;
        #[cfg(unix)]
        File::open(dir)?.sync_all()?;
        Ok(())
    }
}
pub(super) struct Startup {
    pub identity: tls::Identity,
    pub epoch: u64,
    pub contacts: HashMap<String, Contact>,
    pub rules: Vec<(Artifact, Sharing)>,
    pub store: Option<Store>,
}
impl Startup {
    pub fn ephemeral() -> Result<Self> {
        Ok(Self {
            identity: tls::Identity::new()?,
            epoch: 0,
            contacts: HashMap::new(),
            rules: vec![],
            store: None,
        })
    }
}
impl Peer {
    /// Use a private, per-node state directory outside the checkout.
    pub fn bind_persistent(
        pool: Pool,
        models: Vec<Artifact>,
        shared: bool,
        addr: SocketAddr,
        dir: &Path,
    ) -> Result<Self> {
        let store = Store::open(dir)?;
        let data = &store.data;
        let identity = tls::Identity {
            cert: data.cert.clone().into(),
            key: data.key.clone().into(),
        };
        let mut contacts = HashMap::new();
        for (id, v) in &data.contacts {
            let peer = Contact::import(v.clone())?;
            ensure(peer.fingerprint() == *id, "invalid stored pin")?;
            contacts.insert(id.clone(), peer);
        }
        let startup = Startup {
            identity,
            epoch: u64::from(data.epoch),
            contacts,
            rules: data.rules.clone(),
            store: Some(store),
        };
        Self::bind_state(pool, models, shared, addr, startup, |_, _| Ok(()))
    }
}
impl Node {
    pub(super) fn save_contact(&self, id: &str, contact: Option<&Contact>) -> Result<()> {
        if let Some(s) = self.store.lock().unwrap().as_mut() {
            let old = s.data.contacts.remove(id);
            if let Some(c) = contact {
                s.data.contacts.insert(id.to_owned(), c.export());
            }
            if let Err(e) = s.persist() {
                s.data.contacts.remove(id);
                if let Some(v) = old {
                    s.data.contacts.insert(id.to_owned(), v);
                }
                return Err(e);
            }
        }
        Ok(())
    }
    pub(super) fn save_rules(&self, rules: &[(Artifact, Sharing)]) -> Result<()> {
        if let Some(s) = self.store.lock().unwrap().as_mut() {
            let old = std::mem::replace(&mut s.data.rules, rules.to_vec());
            if let Err(e) = s.persist() {
                s.data.rules = old;
                return Err(e);
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_restart_revoke_and_corruption() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let start = || {
            Peer::bind_persistent(
                Pool::Cpu,
                vec![Artifact::Qwen],
                true,
                "127.0.0.1:0".parse()?,
                &tmp.path().join("node"),
            )
        };
        let other = Peer::start(vec![], false)?;
        let a = start()?;
        assert!(start().is_err());
        a.enroll(other.contact(), other.id())?;
        other.enroll(a.contact(), a.id())?;
        a.set_rules(vec![(Artifact::Qwen, Sharing::LocalOnly)])?;
        let id = a.id().to_owned();
        assert!(a.node.resolve(Artifact::Qwen, &id).is_err());
        let serial = a.node.serial.load(Ordering::Relaxed);
        drop(a);
        let b = start()?;
        assert_eq!(b.id(), id);
        assert!(b.node.serial.load(Ordering::Relaxed) > serial);
        assert!(!b.node.permits(Artifact::Qwen, other.id()));
        b.profile(other.id())?;
        b.revoke(other.id())?;
        drop(b);
        let c = start()?;
        assert!(c.profile(other.id()).is_err());
        drop(c);
        fs::write(tmp.path().join("node/identity.local.bin"), b"broken")?;
        assert!(start().is_err());
        Ok(())
    }
}
