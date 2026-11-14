
"use client";

import { useEffect, useState, ReactNode } from "react";
import { useRouter } from "next/navigation";
import { Loader2 } from "lucide-react";
import { getCurrentUser } from "@/lib/auth";

export default function WorkspaceLayout({
  children,
}: {
  children: ReactNode;
}) {
  const router = useRouter();
  const [checking, setChecking] = useState(true);
  const [authorized, setAuthorized] = useState(false);

  useEffect(() => {
    let active = true;

    async function verifySession() {
      try {
        await getCurrentUser();

        if (active) {
          setAuthorized(true);
        }
      } catch {
        if (active) {
          router.replace("/login");
        }
      } finally {
        if (active) {
          setChecking(false);
        }
      }
    }

    verifySession();

    return () => {
      active = false;
    };
  }, [router]);

  if (checking || !authorized) {
    return (
      <main className="auth-page">
        <div className="auth-card" style={{ textAlign: "center" }}>
          <div className="auth-brand" style={{ justifyContent: "center" }}>
            <span className="auth-brand-mark">A</span>
            <span>AegisAI</span>
          </div>

          <Loader2
            size={30}
            className="auth-spinner"
            style={{ margin: "35px auto 15px", color: "#285448" }}
          />

          <h2 style={{ fontSize: "18px" }}>
            Verifying your session
          </h2>

          <p style={{ color: "#777e76", fontSize: "13px" }}>
            Securing your intelligence workspace...
          </p>
        </div>
      </main>
    );
  }

  return <>{children}</>;
}
