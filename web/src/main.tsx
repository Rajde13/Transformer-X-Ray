import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "./styles/app.css";
import { Ablations } from "./pages/Ablations";
import { Explore } from "./pages/Explore";
import { Intro } from "./pages/Intro";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Routes>
        <Route path="/" element={<Intro />} />
        <Route path="/explore" element={<Explore />} />
        <Route path="/ablations" element={<Ablations />} />
        <Route path="*" element={<Intro />} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
