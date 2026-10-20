"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { loginUser, registerUser, ApiError } from "@/lib/api";
import { SESSION_EXPIRED_KEY, useAuth } from "@/lib/auth-context";

export default function LoginPage() {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { login } = useAuth();
  const router = useRouter();

  const isLogin = mode === "login";

  // Set by AuthProvider when a request came back 401, so the user knows why
  // they were sent here rather than seeing the form with no explanation.
  useEffect(() => {
    if (window.sessionStorage.getItem(SESSION_EXPIRED_KEY)) {
      window.sessionStorage.removeItem(SESSION_EXPIRED_KEY);
      setError("Your session has expired. Please log in again.");
    }
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const result = isLogin ? await loginUser(email, password) : await registerUser(email, password);
      login(result.access_token);
      router.push("/onboarding");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Backend is not reachable");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex w-full min-h-screen">
      <div className="hidden md:flex flex-1 flex-col justify-between p-14 text-white bg-gradient-to-br from-[#2c3a63] to-[#181f38]">
        <div className="flex items-center gap-2.5">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none">
            <path d="M12 3L21 8V16L12 21L3 16V8L12 3Z" stroke="white" strokeWidth="1.75" strokeLinejoin="round" />
            <path d="M12 3V21M3 8L12 13L21 8" stroke="white" strokeWidth="1.75" strokeLinejoin="round" />
          </svg>
          <span className="font-display font-semibold text-lg">Career Growth Copilot</span>
        </div>

        <div className="max-w-md">
          <div className="font-display font-bold text-[34px] leading-tight mb-4">
            See exactly what stands between you and your next role.
          </div>
          <div className="text-[15px] leading-relaxed text-white/80">
            Upload your resume, connect GitHub, and get a skill-gap breakdown scored against real market data —
            courses, projects, and jobs included.
          </div>
        </div>

        <div className="flex gap-8">
          <div>
            <div className="font-display font-bold text-2xl">O(T)T</div>
            <div className="text-xs text-white/70 mt-0.5">Optimal-transport skill matching</div>
          </div>
          <div>
            <div className="font-display font-bold text-2xl">Live</div>
            <div className="text-xs text-white/70 mt-0.5">Job listings per role</div>
          </div>
        </div>
      </div>

      <div className="flex-1 flex items-center justify-center p-10 bg-bg">
        <div className="w-full max-w-[380px]">
          <div className="flex gap-1 bg-accent-soft p-1 rounded-[10px] mb-8">
            <button
              type="button"
              onClick={() => setMode("login")}
              className={`flex-1 text-center py-2.5 rounded-lg font-display font-semibold text-[13.5px] ${
                isLogin ? "bg-white text-accent shadow-sm" : "text-muted"
              }`}
            >
              Log in
            </button>
            <button
              type="button"
              onClick={() => setMode("register")}
              className={`flex-1 text-center py-2.5 rounded-lg font-display font-semibold text-[13.5px] ${
                !isLogin ? "bg-white text-accent shadow-sm" : "text-muted"
              }`}
            >
              Register
            </button>
          </div>

          <h2 className="font-display text-2xl mb-1.5">{isLogin ? "Welcome back" : "Create your account"}</h2>
          <p className="text-muted text-sm mb-7">
            {isLogin ? "Log in to continue your career plan." : "Start your personalized career plan."}
          </p>

          <form onSubmit={handleSubmit} className="flex flex-col gap-4">
            <div className="flex flex-col gap-1.5">
              <label className="text-[13px] font-semibold">Email</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="px-3.5 py-2.5 rounded-lg border-[1.5px] border-border text-sm bg-surface"
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <label className="text-[13px] font-semibold">Password</label>
              <input
                type="password"
                required
                minLength={isLogin ? undefined : 8}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={isLogin ? "••••••••" : "Minimum 8 characters"}
                className="px-3.5 py-2.5 rounded-lg border-[1.5px] border-border text-sm bg-surface"
              />
            </div>

            {error && <div className="text-danger text-[13px] bg-danger-soft rounded-lg px-3 py-2">{error}</div>}

            <button
              type="submit"
              disabled={loading}
              className="mt-2 py-3 rounded-lg bg-accent hover:bg-accent-dark text-white font-display font-semibold text-sm flex items-center justify-center gap-2 disabled:opacity-70"
            >
              {loading && (
                <svg width="16" height="16" viewBox="0 0 24 24" className="spin">
                  <circle cx="12" cy="12" r="9" stroke="white" strokeWidth="2.5" fill="none" opacity="0.3" />
                  <path d="M21 12A9 9 0 0012 3" stroke="white" strokeWidth="2.5" fill="none" />
                </svg>
              )}
              <span>{loading ? (isLogin ? "Logging in…" : "Creating account…") : isLogin ? "Log in" : "Create account"}</span>
            </button>
          </form>

          <div className="mt-6 text-center text-[13px] text-muted">
            By continuing you agree to the honest-numbers policy: every score shown is computed, never guessed.
          </div>
        </div>
      </div>
    </div>
  );
}
