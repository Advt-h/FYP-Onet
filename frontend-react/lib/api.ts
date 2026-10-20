import type { CacheState, PipelineResponse, Profile, ProfileInput, Skill } from "./types";

const BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

// Fired when an authenticated request comes back 401: the token expired, or
// the server's database was reset and the user no longer exists. AuthProvider
// listens for it, clears the token, and the page's useRequireAuth() sends the
// user back to /login -- instead of leaving them stuck on "Could not validate
// credentials" with no way out but clearing site data.
export const AUTH_EXPIRED_EVENT = "cgc:auth-expired";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function extractErrorMessage(response: Response, fallback: string): Promise<string> {
  try {
    const data = await response.json();
    if (data && typeof data === "object") {
      const detail = (data as { detail?: unknown }).detail;
      if (Array.isArray(detail)) {
        return detail.map((item) => (typeof item === "object" ? (item as { msg?: string }).msg : item)).join("; ");
      }
      if (detail) return String(detail);
    }
  } catch {
    // response wasn't JSON -- fall through to fallback
  }
  return fallback;
}

async function request<T>(
  path: string,
  options: RequestInit & { token?: string | null; fallbackError?: string } = {}
): Promise<T> {
  const { token, fallbackError, headers, ...rest } = options;
  const finalHeaders = new Headers(headers);
  if (token) finalHeaders.set("Authorization", `Bearer ${token}`);

  const response = await fetch(`${BASE_URL}${path}`, { ...rest, headers: finalHeaders });

  if (!response.ok) {
    // Only when a token was sent: a 401 from /auth/login is a wrong password,
    // not an expired session.
    if (response.status === 401 && token && typeof window !== "undefined") {
      window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
    }
    const message = await extractErrorMessage(response, fallbackError || `Request to ${path} failed`);
    throw new ApiError(response.status, message);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function registerUser(email: string, password: string) {
  await request<{ id: number; email: string }>("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
    fallbackError: "Registration failed",
  });
  return loginUser(email, password);
}

export async function loginUser(email: string, password: string) {
  const body = new URLSearchParams();
  body.set("username", email);
  body.set("password", password);
  return request<{ access_token: string; token_type: string }>("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body,
    fallbackError: "Login failed",
  });
}

export async function getMyProfile(token: string): Promise<Profile | null> {
  try {
    return await request<Profile>("/profile/me", { token, fallbackError: "Could not load profile" });
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  }
}

export async function saveProfile(token: string, profile: ProfileInput): Promise<Profile> {
  return request<Profile>("/profile", {
    method: "POST",
    token,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
    fallbackError: "Could not save profile",
  });
}

export async function getSkills(token: string): Promise<Skill[]> {
  return request<Skill[]>("/profile/skills", { token, fallbackError: "Could not load skills" });
}

export async function addSkills(token: string, skillNames: string[]): Promise<Skill[]> {
  return request<Skill[]>("/profile/skills", {
    method: "POST",
    token,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(skillNames.map((skill_name) => ({ skill_name, source: "manual_input", confidence: 1.0 }))),
    fallbackError: "Could not add skills",
  });
}

export async function uploadResume(token: string, file: File): Promise<{ extracted_skills: { skill: string; score: number }[] }> {
  const form = new FormData();
  form.append("file", file);
  return request("/resume/upload", {
    method: "POST",
    token,
    body: form,
    fallbackError: "Could not upload resume",
  });
}

export async function getAvailableRoles(token: string): Promise<string[]> {
  return request<string[]>("/recommend/roles", { token, fallbackError: "Could not load role list" });
}

export async function getCacheState(token: string): Promise<CacheState> {
  return request<CacheState>("/debug/cache-state", { token, fallbackError: "Could not load cache state" });
}

export async function runPipeline(
  token: string,
  args: { file?: File | null; targetRole: string; forceGithubRefresh?: boolean }
): Promise<PipelineResponse> {
  const form = new FormData();
  if (args.file) form.append("file", args.file);
  form.append("target_role", args.targetRole);
  if (args.forceGithubRefresh) form.append("force_github_refresh", "true");

  return request<PipelineResponse>("/agent/run-pipeline-cached", {
    method: "POST",
    token,
    body: form,
    fallbackError: "Could not generate recommendation",
  });
}
