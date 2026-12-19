import { NextResponse } from "next/server";
import { FALLBACK_ROLES, getApiBaseUrl } from "@/lib/server";

export async function GET() {
  const baseUrl = getApiBaseUrl();
  if (!baseUrl) {
    return NextResponse.json({ available_roles: FALLBACK_ROLES, source: "fallback" });
  }

  try {
    const res = await fetch(`${baseUrl}/roles`, {
      cache: "no-store",
      signal: AbortSignal.timeout(10000),
    });
    if (!res.ok) {
      return NextResponse.json({ available_roles: FALLBACK_ROLES, source: "fallback" });
    }
    const data = await res.json();
    return NextResponse.json({
      available_roles: Array.isArray(data.available_roles)
        ? data.available_roles
        : FALLBACK_ROLES,
      source: "backend",
    });
  } catch {
    return NextResponse.json({ available_roles: FALLBACK_ROLES, source: "fallback" });
  }
}
