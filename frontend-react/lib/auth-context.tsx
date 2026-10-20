"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { AUTH_EXPIRED_EVENT } from "./api";

interface AuthContextValue {
  token: string | null;
  isReady: boolean;
  login: (token: string) => void;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

const STORAGE_KEY = "cgc_access_token";

// Read once by the login page to explain why the user landed there.
export const SESSION_EXPIRED_KEY = "cgc_session_expired";

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [token, setToken] = useState<string | null>(null);
  const [isReady, setIsReady] = useState(false);

  useEffect(() => {
    setToken(window.localStorage.getItem(STORAGE_KEY));
    setIsReady(true);
  }, []);

  const login = useCallback((newToken: string) => {
    window.localStorage.setItem(STORAGE_KEY, newToken);
    setToken(newToken);
  }, []);

  const logout = useCallback(() => {
    window.localStorage.removeItem(STORAGE_KEY);
    setToken(null);
  }, []);

  useEffect(() => {
    const onExpired = () => {
      window.sessionStorage.setItem(SESSION_EXPIRED_KEY, "1");
      logout();
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired);
  }, [logout]);

  return <AuthContext.Provider value={{ token, isReady, login, logout }}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
