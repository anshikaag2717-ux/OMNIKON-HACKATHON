import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
// Self-hosted variable fonts (no requests to third-party font servers).
import "@fontsource-variable/inter";
import "@fontsource-variable/dm-sans";
import "./index.css";
import "./styles/app.css";
import App from "./App.jsx";
import { initialTheme } from "./lib/hooks.js";

// Apply the theme before the first paint to avoid a light/dark flash.
document.documentElement.dataset.theme = initialTheme();

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
