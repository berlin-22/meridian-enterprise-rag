import crypto from "crypto";

function base64Url(input: Buffer | string): string {
  return Buffer.from(input)
    .toString("base64")
    .replace(/=/g, "")
    .replace(/\+/g, "-")
    .replace(/\//g, "_");
}

export function signDemoJwt(
  secret: string,
  payload: { sub: string; role: string; approved_restricted_resources?: string[] },
  ttlSeconds = 300
): string {
  const header = base64Url(JSON.stringify({ alg: "HS256", typ: "JWT" }));
  const now = Math.floor(Date.now() / 1000);
  const body = base64Url(
    JSON.stringify({
      sub: payload.sub,
      role: payload.role,
      approved_restricted_resources: payload.approved_restricted_resources ?? [],
      iat: now,
      exp: now + ttlSeconds,
    })
  );
  const signature = base64Url(
    crypto.createHmac("sha256", secret).update(`${header}.${body}`).digest()
  );
  return `${header}.${body}.${signature}`;
}

export function getApiBaseUrl(): string {
  return (process.env.MERIDIAN_API_BASE_URL || "").replace(/\/+$/, "");
}

export const FALLBACK_ROLES = [
  "AUDITOR",
  "BILLING_ANALYST",
  "BILLING_MANAGER",
  "CHARGING_ENGINEER",
  "FINANCE_CONTROLLER",
  "FLEET_ANALYST",
  "HR_PARTNER",
  "MAINTENANCE_LEAD",
  "PLATFORM_ENGINEER",
  "PROCUREMENT_OFFICER",
  "SECURITY_OFFICER",
  "SUPPORT_AGENT",
  "SUPPORT_LEAD",
  "SYS_ADMIN",
  "WAREHOUSE_SUPERVISOR",
];
