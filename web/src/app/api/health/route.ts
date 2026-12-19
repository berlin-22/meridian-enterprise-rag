import { NextResponse } from "next/server";
import { getApiBaseUrl } from "@/lib/server";

export async function GET() {
  const baseUrl = getApiBaseUrl();
  if (!baseUrl) {
    return NextResponse.json(
      {
        status: "unconfigured",
        detail: "MERIDIAN_API_BASE_URL is not configured yet.",
      },
      { status: 503 }
    );
  }

  try {
    const res = await fetch(`${baseUrl}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(15000),
    });
    const data = await res.json();
    return NextResponse.json(data, { status: res.status });
  } catch (err) {
    return NextResponse.json(
      {
        status: "unreachable",
        detail: err instanceof Error ? err.message : "Backend unreachable",
      },
      { status: 502 }
    );
  }
}
