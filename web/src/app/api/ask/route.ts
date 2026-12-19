import { NextRequest, NextResponse } from "next/server";
import { FALLBACK_ROLES, getApiBaseUrl, signDemoJwt } from "@/lib/server";

export const maxDuration = 60;

export async function POST(req: NextRequest) {
  const baseUrl = getApiBaseUrl();
  if (!baseUrl) {
    return NextResponse.json(
      { detail: "MERIDIAN_API_BASE_URL is not configured yet on Vercel." },
      { status: 503 }
    );
  }

  let body: {
    question?: string;
    role?: string;
    top_k?: number;
    conversation_history?: Array<{ role: string; content: string }>;
  };
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON body." }, { status: 400 });
  }

  const question = (body.question || "").trim();
  const role = (body.role || "SUPPORT_AGENT").trim().toUpperCase();
  if (!question) {
    return NextResponse.json({ detail: "Question cannot be empty." }, { status: 400 });
  }
  if (!FALLBACK_ROLES.includes(role)) {
    return NextResponse.json({ detail: `Unsupported role: ${role}` }, { status: 400 });
  }

  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const secret = (process.env.API_AUTH_TOKEN || "").trim();
  if (secret) {
    const token = signDemoJwt(secret, {
      sub: `demo-${role.toLowerCase()}`,
      role,
    });
    headers["Authorization"] = `Bearer ${token}`;
  }

  const history = Array.isArray(body.conversation_history)
    ? body.conversation_history.slice(-4).map((t) => ({
        role: t.role === "assistant" ? "assistant" : "user",
        content: String(t.content || "").slice(0, 4000),
      }))
    : [];

  try {
    const res = await fetch(`${baseUrl}/ask`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        user_id: `demo-${role.toLowerCase()}`,
        role,
        question,
        top_k: Math.min(Math.max(Number(body.top_k) || 5, 1), 10),
        conversation_history: history,
      }),
      cache: "no-store",
      signal: AbortSignal.timeout(55000),
    });

    const data = await res.json().catch(() => ({ detail: `Upstream error (${res.status})` }));
    return NextResponse.json(data, { status: res.status });
  } catch (err) {
    return NextResponse.json(
      {
        detail:
          err instanceof Error
            ? `Backend request failed: ${err.message}`
            : "Backend request failed",
      },
      { status: 502 }
    );
  }
}
