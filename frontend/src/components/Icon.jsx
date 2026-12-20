import { ICON, STROKE } from "../lib/icons.js";

/**
 * Render a Lucide icon with the shared stroke and size. Decorative by
 * default (aria-hidden); pass `label` when the icon itself carries meaning.
 */
export function Icon({ as: Component, size = ICON.control, className = "", label }) {
  return (
    <Component size={size} strokeWidth={STROKE} className={`icon ${className}`}
      aria-hidden={label ? undefined : true} aria-label={label} role={label ? "img" : undefined} focusable="false" />
  );
}
