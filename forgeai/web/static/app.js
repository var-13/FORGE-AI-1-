/* ForgeAI Web Application Shared Helpers */

window.ForgeUI = (() => {
  function initTheme() {
    const saved = localStorage.getItem("forgeai_theme");
    const htmlTheme = document.documentElement.getAttribute("data-theme") || "dark";
    const theme = saved || htmlTheme;
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) btn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("forgeai_theme", next);
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) btn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ theme: next }),
    }).catch(() => {});
  }

  function toggleSidebar() {
    const sb = document.getElementById("sidebar");
    if (sb) sb.classList.toggle("open");
  }

  function toast(message, kind = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = "toast";
    if (kind === "error") el.style.borderColor = "var(--red)";
    if (kind === "success") el.style.borderColor = "var(--green)";
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || data.message || `Request failed (${resp.status})`);
    }
    return data;
  }

  async function refreshModelBadge() {
    const badge = document.getElementById("model-status-badge");
    if (!badge) return;
    try {
      const status = await apiJson("/api/status");
      if (status.ready) {
        badge.className = "badge badge-green";
        badge.textContent = `Model Ready · ${status.generator.model}`;
      } else {
        badge.className = "badge badge-red";
        badge.textContent = `Model Offline · ${status.generator.model}`;
        badge.title = status.generator.message || "Model unavailable";
      }
    } catch {
      badge.className = "badge badge-amber";
      badge.textContent = "Status Unknown";
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    refreshModelBadge();
  });

  return { toggleTheme, toggleSidebar, toast, apiJson, refreshModelBadge, escapeHtml };
})();
