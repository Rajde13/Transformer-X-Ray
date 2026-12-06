import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

export const PAPER_URL = "https://arxiv.org/abs/1706.03762";
export const REPO_URL = "https://github.com/Rajde13/Transformer-X-Ray";

/** A banner over a bar that retracts on the way down and returns on the way up. */
export function SiteNav() {
  const [hidden, setHidden] = useState(false);
  useEffect(() => {
    let last = window.scrollY;
    const on = () => {
      const y = window.scrollY;
      setHidden(y > 160 && y > last);
      last = y;
    };
    window.addEventListener("scroll", on, { passive: true });
    return () => window.removeEventListener("scroll", on);
  }, []);
  return (
    <header className={`sitenav${hidden ? " is-hidden" : ""}`}>
      <p className="sitenav__banner">
        <span className="container">
          Built from <a href={PAPER_URL}>Attention Is All You Need</a>, Vaswani et al., 2017.
        </span>
      </p>
      <nav className="sitenav__bar container" aria-label="Site">
        <Link to="/" className="wordmark">
          Transformer X-Ray
        </Link>
        <ul>
          <li>
            <Link to="/explore">Explore</Link>
          </li>
          <li>
            <Link to="/ablations">Ablations</Link>
          </li>
          <li>
            <a href={PAPER_URL}>The paper</a>
          </li>
          <li>
            <a href={REPO_URL}>Source</a>
          </li>
        </ul>
        <Link to="/explore?s=Ein%20Mann%20f%C3%A4hrt%20Fahrrad." className="btn btn--secondary btn--small">
          Open the X-Ray
        </Link>
      </nav>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="mast">
      <div className="container">
        <p className="mast__word">Transformer X-Ray</p>
        <ul className="mast__links">
          <li>
            <Link to="/explore">Explore</Link>
          </li>
          <li>
            <Link to="/ablations">Ablations</Link>
          </li>
          <li>
            <a href={PAPER_URL}>Attention Is All You Need</a>
          </li>
          <li>
            <a href={REPO_URL}>Source code on GitHub</a>
          </li>
        </ul>
        <p className="mast__note">A Transformer written from the paper in PyTorch and trained on Multi30k, German to English.</p>
      </div>
    </footer>
  );
}
