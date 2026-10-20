"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";

export default function Nav() {
  const pathname = usePathname();
  const router = useRouter();
  const { logout } = useAuth();

  const items = [
    { href: "/onboarding", label: "Onboarding" },
    { href: "/recommendation", label: "Recommendation" },
  ];

  return (
    <div className="flex items-center justify-between px-10 py-4 bg-surface border-b border-border">
      <div className="flex items-center gap-2.5">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
          <path d="M12 3L21 8V16L12 21L3 16V8L12 3Z" stroke="#4F5FD6" strokeWidth="1.75" strokeLinejoin="round" />
          <path d="M12 3V21M3 8L12 13L21 8" stroke="#4F5FD6" strokeWidth="1.75" strokeLinejoin="round" />
        </svg>
        <span className="font-display font-semibold text-base">Career Growth Copilot</span>
      </div>

      <div className="flex gap-1 bg-bg p-1 rounded-lg">
        {items.map((item) => {
          const active = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`px-[18px] py-2 rounded-md font-semibold text-[13.5px] ${
                active ? "bg-surface shadow-sm text-accent" : "text-muted"
              }`}
            >
              {item.label}
            </Link>
          );
        })}
      </div>

      <button
        onClick={() => {
          logout();
          router.push("/login");
        }}
        className="text-[13px] font-semibold text-muted hover:text-text"
      >
        Log out
      </button>
    </div>
  );
}
