use super::*;
use rustls::{
    ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection, StreamOwned,
    pki_types::{CertificateDer, PrivatePkcs8KeyDer},
    server::WebPkiClientVerifier,
};

pub struct Identity {
    pub cert: CertificateDer<'static>,
    key: PrivatePkcs8KeyDer<'static>,
}
impl Identity {
    pub fn new() -> Result<Self> {
        let c = rcgen::generate_simple_self_signed(vec!["localhost".into()])?;
        Ok(Self {
            cert: c.cert.der().clone(),
            key: c.signing_key.serialize_der().into(),
        })
    }
}
pub trait Duplex: Read + Write + Send {}
impl<T: Read + Write + Send> Duplex for T {}
fn setup(s: &TcpStream) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(WAIT))?;
    s.set_write_timeout(Some(WAIT))?;
    Ok(())
}
impl Node {
    pub fn dial(&self, to: &str) -> Result<Pipe> {
        let peer = self.contact(to)?;
        let mut roots = RootCertStore::empty();
        roots.add(peer.cert)?;
        let cfg = ClientConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_root_certificates(roots)
            .with_client_auth_cert(vec![self.tls.cert.clone()], self.tls.key.clone_key().into())?;
        let mut tls = ClientConnection::new(Arc::new(cfg), "localhost".try_into()?)?;
        let mut sock = TcpStream::connect_timeout(&peer.addr, WAIT)?;
        setup(&sock)?;
        tls.complete_io(&mut sock)?;
        ensure(
            tls.peer_certificates()
                .and_then(|c| c.first())
                .is_some_and(|x| hash(x) == to),
            "server identity",
        )?;
        Ok(Pipe::new(
            to.to_owned(),
            Box::new(StreamOwned::new(tls, sock)),
        ))
    }
    pub fn accept(&self, mut sock: TcpStream) -> Result<Pipe> {
        setup(&sock)?;
        let mut roots = RootCertStore::empty();
        for p in self.book.lock().unwrap().values() {
            roots.add(p.cert.clone())?;
        }
        let verifier =
            WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider()).build()?;
        let cfg = ServerConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_client_cert_verifier(verifier)
            .with_single_cert(vec![self.tls.cert.clone()], self.tls.key.clone_key().into())?;
        let mut tls = ServerConnection::new(Arc::new(cfg))?;
        tls.complete_io(&mut sock)?;
        let from = hash(
            tls.peer_certificates()
                .and_then(|c| c.first())
                .ok_or("client certificate")?,
        );
        self.contact(&from)?;
        Ok(Pipe::new(from, Box::new(StreamOwned::new(tls, sock))))
    }
}

// The loopback harness uses conventional TLS 1.3 with ring on Windows and Linux.
// Review hybrid key exchange and packaging before adopting an external listener.
#[allow(deprecated)]
fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}
