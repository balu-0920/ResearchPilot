import { NextResponse, type NextRequest } from "next/server";

const TOKEN_COOKIE = "rp_token";
const PROTECTED = ["/dashboard", "/projects", "/settings"];
const AUTH_PAGES = ["/login", "/register"];

const matches = (path: string, bases: string[]) => bases.some((b) => path === b || path.startsWith(`${b}/`));

export function middleware(req: NextRequest) {
  const { pathname, search } = req.nextUrl;
  const hasToken = Boolean(req.cookies.get(TOKEN_COOKIE)?.value);

  if (matches(pathname, PROTECTED) && !hasToken) {
    const url = req.nextUrl.clone();
    url.pathname = "/login";
    url.search = `?next=${encodeURIComponent(pathname + search)}`;
    return NextResponse.redirect(url);
  }
  if (matches(pathname, AUTH_PAGES) && hasToken) {
    const url = req.nextUrl.clone();
    url.pathname = "/dashboard";
    url.search = "";
    return NextResponse.redirect(url);
  }
  return NextResponse.next();
}

export const config = {
  matcher: ["/dashboard/:path*", "/projects/:path*", "/settings/:path*", "/login", "/register"],
};
