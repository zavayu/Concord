//! Explicit opt-in, restricted to the interface selected at bind. Advertisements
//! are untrusted rendezvous hints. They never alter the enrollment book.
use super::*;
use mdns_sd::{IfKind, Receiver, ServiceDaemon, ServiceEvent, ServiceInfo};
const SERVICE: &str = "_concord._tcp.local.";

pub struct Discovery {
    daemon: ServiceDaemon,
    events: Receiver<ServiceEvent>,
    name: String,
    local: SocketAddr,
}
#[derive(PartialEq, Eq, Debug)]
pub enum Candidate {
    Found(String, Vec<SocketAddr>),
    Removed(String),
}
fn record(id: &str, addr: SocketAddr) -> Result<ServiceInfo> {
    let instance = format!("c-{}", &id[..16]);
    Ok(ServiceInfo::new(
        SERVICE,
        &instance,
        &format!("{instance}.local."),
        addr.ip(),
        addr.port(),
        &[("v", VERSION.to_string().as_str())][..],
    )?)
}
impl Peer {
    /// The caller explicitly approves multicast on this peer's bound interface.
    /// For private overlay routes use Contact::import and leave discovery off.
    pub fn discover(&self) -> Result<Discovery> {
        let info = record(self.id(), self.addr)?;
        let name = info.get_fullname().to_string();
        let daemon = ServiceDaemon::new()?;
        let setup = || -> Result<_> {
            daemon.disable_interface(IfKind::All)?;
            daemon.enable_interface(IfKind::Addr(self.addr.ip()))?;
            daemon.register(info)?;
            Ok(daemon.browse(SERVICE)?)
        };
        match setup() {
            Ok(events) => Ok(Discovery {
                daemon,
                events,
                name,
                local: self.addr,
            }),
            Err(e) => {
                let _ = daemon.shutdown();
                Err(e)
            }
        }
    }
}
impl Discovery {
    pub fn next_candidate(&self, timeout: Duration) -> Result<Option<Candidate>> {
        let end = Instant::now()
            .checked_add(timeout)
            .ok_or("invalid discovery timeout")?;
        while Instant::now() < end {
            match self
                .events
                .recv_timeout(end.saturating_duration_since(Instant::now()))
            {
                Ok(ServiceEvent::ServiceResolved(s))
                    if s.get_fullname() != self.name
                        && s.get_property_val_str("v") == Some(VERSION.to_string().as_str()) =>
                {
                    let endpoints: Vec<_> = s
                        .get_addresses()
                        .iter()
                        .map(|ip| SocketAddr::new(ip.to_ip_addr(), s.get_port()))
                        .filter(|a| {
                            private_endpoint(*a)
                                && a.port() != 0
                                && *a != self.local
                                && a.is_ipv4() == self.local.is_ipv4()
                                && a.ip().is_loopback() == self.local.ip().is_loopback()
                        })
                        .take(8)
                        .collect();
                    if !endpoints.is_empty() {
                        return Ok(Some(Candidate::Found(s.get_fullname().into(), endpoints)));
                    }
                }
                Ok(ServiceEvent::ServiceRemoved(_, name)) if name != self.name => {
                    return Ok(Some(Candidate::Removed(name)));
                }
                Ok(_) => continue,
                Err(mdns_sd::RecvTimeoutError::Timeout) => break,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(None)
    }
}
impl Drop for Discovery {
    fn drop(&mut self) {
        let _ = self.daemon.unregister(&self.name);
        let _ = self.daemon.shutdown();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minimal_record() -> Result<()> {
        let peer = Peer::start(vec![Artifact::Qwen], true)?;
        let info = record(peer.id(), peer.addr)?;
        assert_eq!(info.get_properties().len(), 1);
        assert!(!info.get_fullname().contains(peer.id()));
        assert_eq!(info.get_port(), peer.addr.port());
        Ok(())
    }
    #[test]
    #[ignore = "requires loopback multicast"]
    fn local_candidates_do_not_enroll() -> Result<()> {
        let a = Peer::start(vec![], false)?;
        let b = Peer::start(vec![], false)?;
        let browser = a.discover()?;
        let _advert = b.discover()?;
        let deadline = Instant::now() + Duration::from_secs(6);
        while let Some(event) =
            browser.next_candidate(deadline.saturating_duration_since(Instant::now()))?
        {
            if matches!(event,Candidate::Found(_,ref endpoints) if endpoints.contains(&b.addr)) {
                assert!(a.node.contact(b.id()).is_err());
                return Ok(());
            }
        }
        Err("missing loopback advertisement".into())
    }
}
