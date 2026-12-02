/**
 * The datafox mark: a geometric fox head in warm russet, cream cheeks and espresso tips.
 * Subtle ear perk on hover in CSS; static and crisp as a favicon.
 */

const INK = '#2b211d';
const FUR = '#e0602b';
const FUR_DARK = '#c2481a';
const FUR_LIGHT = '#ef7b45';
const CREAM = '#fff5e8';
const EAR_INNER = '#f8d5b8';

const EAR_LEFT =
  '<g class="fox-ear left">' +
  `<path d="M18 44 L14 14 L40 28 Z" fill="${FUR_DARK}" stroke="${INK}" stroke-width="2.4" stroke-linejoin="round"/>` +
  `<path d="M14 14 L26 20.5 L16.2 28 Z" fill="${INK}"/>` +
  `<path d="M21 37 L19.5 23 L33 30 Z" fill="${EAR_INNER}"/>` +
  '</g>';

const EAR_RIGHT =
  '<g class="fox-ear right">' +
  `<path d="M78 44 L82 14 L56 28 Z" fill="${FUR_DARK}" stroke="${INK}" stroke-width="2.4" stroke-linejoin="round"/>` +
  `<path d="M82 14 L70 20.5 L79.8 28 Z" fill="${INK}"/>` +
  `<path d="M75 37 L76.5 23 L63 30 Z" fill="${EAR_INNER}"/>` +
  '</g>';

const HEAD = [
  `<path d="M16 45 L30 28 L48 25 L66 28 L80 45 L72 64 L48 82 L24 64 Z" fill="${FUR}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`,
  `<path d="M48 27 L58 46 L48 56 L38 46 Z" fill="${FUR_LIGHT}" opacity="0.55"/>`,
  `<path d="M17.5 47 Q32 49 48 64 L48 80.5 L25 63.5 Z" fill="${CREAM}"/>`,
  `<path d="M78.5 47 Q64 49 48 64 L48 80.5 L71 63.5 Z" fill="${CREAM}"/>`,
  `<path d="M16 45 L30 28 L48 25 L66 28 L80 45 L72 64 L48 82 L24 64 Z" fill="none" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`,
  `<ellipse cx="35.5" cy="52" rx="3.4" ry="4" fill="${INK}"/>`,
  `<ellipse cx="60.5" cy="52" rx="3.4" ry="4" fill="${INK}"/>`,
  `<circle cx="36.6" cy="50.6" r="1.15" fill="#fffdfa"/>`,
  `<circle cx="61.6" cy="50.6" r="1.15" fill="#fffdfa"/>`,
  `<path d="M42.5 67.5 L53.5 67.5 L48 74.5 Z" fill="${INK}" stroke="${INK}" stroke-width="1.4" stroke-linejoin="round"/>`,
  `<path d="M44 76.5 Q48 79.5 52 76.5" fill="none" stroke="${INK}" stroke-width="1.8" stroke-linecap="round"/>`,
].join('');

/** The hero mark, with classes site.css animates subtly on hover. */
export function foxMark(size: number): string {
  return `<svg class="mark" width="${size}" height="${size}" viewBox="0 0 96 96" fill="none" aria-hidden="true">
${EAR_LEFT}
${EAR_RIGHT}
<g class="fox-head">${HEAD}</g>
</svg>`;
}

/** Static favicon SVG. */
export function faviconSvg(): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="8 8 80 80" fill="none">${EAR_LEFT}${EAR_RIGHT}${HEAD}</svg>\n`;
}
