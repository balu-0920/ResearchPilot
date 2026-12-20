/**
 * The JWT lives in a cookie so that Next.js middleware can gate protected
 * pages on the server, and the API client can attach it as a Bearer token.
 * Trade-off: it is readable by JS (not httpOnly), so XSS hygiene matters.
 */
export const TOKEN_COOKIE = "rp_token";

function expiryFromJwt(token: string): number | null {
  try {
    const payload = JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
    return typeof payload.exp === "number" ? payload.exp : null;
  } catch {
    return null;
  }
}

export function getToken(): string | null {
  if (typeof document === "undefined") return null;
  const match = document.cookie.split("; ").find((c) => c.startsWith(`${TOKEN_COOKIE}=`));
  return match ? decodeURIComponent(match.slice(TOKEN_COOKIE.length + 1)) : null;
}

export function setToken(token: string): void {
  const exp = expiryFromJwt(token);
  const maxAge = exp ? Math.max(exp - Math.floor(Date.now() / 1000), 0) : 3600;
  const secure = window.location.protocol === "https:" ? "; Secure" : "";
  document.cookie = `${TOKEN_COOKIE}=${encodeURIComponent(token)}; Path=/; Max-Age=${maxAge}; SameSite=Lax${secure}`;
}

export function clearToken(): void {
  document.cookie = `${TOKEN_COOKIE}=; Path=/; Max-Age=0; SameSite=Lax`;
}
