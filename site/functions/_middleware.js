// HTTP Basic authentication for every request to the site (pages, assets, preview deployments).
// The credentials are Cloudflare Pages secrets SITE_USER and SITE_PASSWORD, never part of the
// repository or of the page:
//   npx wrangler pages secret put SITE_USER --project-name <project>
//   npx wrangler pages secret put SITE_PASSWORD --project-name <project>
// Without them the site refuses every request (fails closed).
const enc = new TextEncoder();

async function same(a, b) {
  // compare SHA-256 digests in constant time, so the response time leaks nothing about either value
  const [x, y] = await Promise.all([crypto.subtle.digest("SHA-256", enc.encode(a)),
                                    crypto.subtle.digest("SHA-256", enc.encode(b))]);
  const u = new Uint8Array(x), v = new Uint8Array(y);
  let diff = 0;
  for (let i = 0; i < u.length; i++) diff |= u[i] ^ v[i];
  return diff === 0;
}

function challenge() {
  return new Response("Authentication required", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="vol-surface", charset="UTF-8"', "Cache-Control": "no-store" },
  });
}

export async function onRequest(context) {
  const { SITE_USER, SITE_PASSWORD } = context.env;
  if (!SITE_USER || !SITE_PASSWORD) {
    return new Response("Site not configured", { status: 503, headers: { "Cache-Control": "no-store" } });
  }
  const [scheme, encoded] = (context.request.headers.get("Authorization") || "").split(" ");
  if (scheme !== "Basic" || !encoded) return challenge();
  let decoded;
  try {
    decoded = atob(encoded);
  } catch {
    return challenge();
  }
  const i = decoded.indexOf(":");
  if (i < 0) return challenge();
  const userOk = await same(decoded.slice(0, i), SITE_USER);
  const passOk = await same(decoded.slice(i + 1), SITE_PASSWORD);
  if (!(userOk && passOk)) return challenge();
  const res = await context.next();
  const out = new Response(res.body, res);
  out.headers.set("Cache-Control", "private, no-store");   // never cached by shared caches
  return out;
}
