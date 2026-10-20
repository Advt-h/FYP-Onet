"use client";

import { useEffect, useRef, useState } from "react";
import Nav from "@/components/Nav";
import { useRequireAuth } from "@/lib/use-require-auth";
import {
  addSkills,
  ApiError,
  getAvailableRoles,
  getMyProfile,
  getSkills,
  saveProfile,
  uploadResume,
} from "@/lib/api";
import type { ProfileInput, Skill } from "@/lib/types";
import { getStoredTargetRole, setStoredTargetRole } from "@/lib/target-role";

const emptyProfile: ProfileInput = {
  name: "",
  education: "",
  experience_years: 0,
  career_goal: "",
  preferred_roles: [],
  preferred_location: "",
  github_username: "",
};

export default function OnboardingPage() {
  const token = useRequireAuth();

  const [profile, setProfile] = useState<ProfileInput>(emptyProfile);
  const [preferredRolesText, setPreferredRolesText] = useState("");
  const [savingProfile, setSavingProfile] = useState(false);
  const [profileMessage, setProfileMessage] = useState<string | null>(null);
  const [profileError, setProfileError] = useState<string | null>(null);

  const [skills, setSkills] = useState<Skill[]>([]);
  const [newSkillsText, setNewSkillsText] = useState("");
  const [addingSkills, setAddingSkills] = useState(false);

  const [resumeFile, setResumeFile] = useState<File | null>(null);
  const [resumeStatus, setResumeStatus] = useState<{ extractedCount: number } | null>(null);
  const [uploadingResume, setUploadingResume] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [roleCategories, setRoleCategories] = useState<string[]>([]);
  const [roleMode, setRoleMode] = useState<"catalog" | "custom">("catalog");
  const [targetRole, setTargetRole] = useState<string>("");

  useEffect(() => {
    if (!token) return;

    getMyProfile(token).then((data) => {
      if (data) {
        setProfile({
          name: data.name,
          education: data.education ?? "",
          experience_years: data.experience_years ?? 0,
          career_goal: data.career_goal ?? "",
          preferred_roles: data.preferred_roles,
          preferred_location: data.preferred_location ?? "",
          github_username: data.github_username ?? "",
        });
        setPreferredRolesText(data.preferred_roles.join(", "));
      }
    });

    getSkills(token).then(setSkills).catch(() => undefined);
    getAvailableRoles(token).then(setRoleCategories).catch(() => undefined);

    const stored = getStoredTargetRole();
    if (stored.role) {
      setTargetRole(stored.role);
      setRoleMode(stored.isCatalog ? "catalog" : "custom");
    }
  }, [token]);

  if (!token) return null;

  async function handleSaveProfile(e: React.FormEvent) {
    e.preventDefault();
    setProfileMessage(null);
    setProfileError(null);
    setSavingProfile(true);
    try {
      const roles = preferredRolesText
        .split(",")
        .map((r) => r.trim())
        .filter(Boolean);
      await saveProfile(token as string, { ...profile, preferred_roles: roles });
      setProfileMessage("Profile saved successfully.");
    } catch (err) {
      setProfileError(err instanceof ApiError ? err.message : "Could not save profile");
    } finally {
      setSavingProfile(false);
    }
  }

  async function handleUploadResume() {
    if (!resumeFile) return;
    setResumeError(null);
    setUploadingResume(true);
    try {
      const result = await uploadResume(token as string, resumeFile);
      setResumeStatus({ extractedCount: result.extracted_skills.length });
      const updated = await getSkills(token as string);
      setSkills(updated);
    } catch (err) {
      setResumeError(err instanceof ApiError ? err.message : "Could not upload resume");
    } finally {
      setUploadingResume(false);
    }
  }

  async function handleAddSkills(e: React.FormEvent) {
    e.preventDefault();
    const names = newSkillsText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!names.length) return;
    setAddingSkills(true);
    try {
      await addSkills(token as string, names);
      const updated = await getSkills(token as string);
      setSkills(updated);
      setNewSkillsText("");
    } catch {
      // surfaced via unchanged skill list; keep UI simple
    } finally {
      setAddingSkills(false);
    }
  }

  function handleRoleModeChange(mode: "catalog" | "custom") {
    setRoleMode(mode);
    if (mode === "catalog") {
      setStoredTargetRole(targetRole || null, true);
    } else {
      setStoredTargetRole(targetRole || null, false);
    }
  }

  function handleCatalogSelect(value: string) {
    setTargetRole(value);
    setStoredTargetRole(value || null, true);
  }

  function handleCustomRoleChange(value: string) {
    setTargetRole(value);
    setStoredTargetRole(value || null, false);
  }

  return (
    <div className="min-h-screen bg-bg">
      <Nav />

      <div className="max-w-[1120px] mx-auto px-10 pt-9 pb-16">
        <div className="mb-7">
          <h1 className="font-display text-2xl">Onboarding</h1>
          <p className="text-muted text-sm mt-1">
            Tell us about yourself, then upload your resume so we can find your skill gaps.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
          <div className="flex flex-col gap-6">
            <form onSubmit={handleSaveProfile} className="card">
              <h3 className="font-display text-base mb-5">Your profile</h3>
              <div className="grid grid-cols-2 gap-4">
                <Field label="Name">
                  <input
                    className="input"
                    value={profile.name}
                    onChange={(e) => setProfile({ ...profile, name: e.target.value })}
                    placeholder="Advait Harish"
                  />
                </Field>
                <Field label="Education">
                  <input
                    className="input"
                    value={profile.education ?? ""}
                    onChange={(e) => setProfile({ ...profile, education: e.target.value })}
                    placeholder="B.E. Computer Science"
                  />
                </Field>
                <div className="col-span-2">
                  <Field label="Experience (years)">
                    <input
                      type="number"
                      min={0}
                      step={0.5}
                      className="input max-w-[140px]"
                      value={profile.experience_years ?? 0}
                      onChange={(e) => setProfile({ ...profile, experience_years: Number(e.target.value) })}
                    />
                  </Field>
                </div>
                <div className="col-span-2">
                  <Field label="Career goal">
                    <textarea
                      className="input"
                      rows={2}
                      value={profile.career_goal ?? ""}
                      onChange={(e) => setProfile({ ...profile, career_goal: e.target.value })}
                      placeholder="e.g. Land an SDE role at a product company within a year"
                    />
                  </Field>
                </div>
                <Field label="Preferred roles">
                  <input
                    className="input"
                    value={preferredRolesText}
                    onChange={(e) => setPreferredRolesText(e.target.value)}
                    placeholder="SDE, ML Engineer"
                  />
                </Field>
                <Field label="Preferred location">
                  <input
                    className="input"
                    value={profile.preferred_location ?? ""}
                    onChange={(e) => setProfile({ ...profile, preferred_location: e.target.value })}
                    placeholder="Bangalore, India"
                  />
                </Field>
              </div>

              {profileMessage && <div className="mt-4 text-success text-sm">{profileMessage}</div>}
              {profileError && <div className="mt-4 text-danger text-sm">{profileError}</div>}

              <button type="submit" disabled={savingProfile} className="btn-primary mt-5 w-full justify-center">
                {savingProfile ? "Saving…" : "Save profile"}
              </button>
            </form>

            <div className="card">
              <h3 className="font-display text-base mb-1">GitHub</h3>
              <p className="text-muted text-[13px] mb-4">
                Public repos, languages, and READMEs supplement skills found in your resume.
              </p>
              <Field label="GitHub username (optional)">
                <input
                  className="input"
                  value={profile.github_username ?? ""}
                  onChange={(e) => setProfile({ ...profile, github_username: e.target.value })}
                  placeholder="octocat"
                />
              </Field>
            </div>

            <div className="card">
              <h3 className="font-display text-base mb-4">Resume</h3>
              <input
                ref={fileInputRef}
                type="file"
                accept="application/pdf"
                className="hidden"
                onChange={(e) => setResumeFile(e.target.files?.[0] ?? null)}
              />
              <div
                onClick={() => fileInputRef.current?.click()}
                className={`border-[1.5px] border-dashed rounded-xl p-7 text-center cursor-pointer ${
                  resumeFile ? "border-success bg-success-soft" : "border-border bg-bg"
                }`}
              >
                {resumeFile ? (
                  <div className="flex flex-col items-center gap-2">
                    <div className="font-semibold text-sm">{resumeFile.name}</div>
                    <div className="text-[12.5px] text-muted">Click to choose a different file</div>
                  </div>
                ) : (
                  <div className="flex flex-col items-center gap-2">
                    <div className="font-semibold text-sm">Click to upload PDF resume</div>
                    <div className="text-[12.5px] text-muted">or drag and drop</div>
                  </div>
                )}
              </div>

              {resumeFile && (
                <button
                  onClick={handleUploadResume}
                  disabled={uploadingResume}
                  className="btn-primary mt-4 w-full justify-center"
                >
                  {uploadingResume ? "Uploading…" : "Upload resume"}
                </button>
              )}

              {resumeStatus && (
                <div className="mt-3 text-success text-sm">
                  Uploaded successfully — {resumeStatus.extractedCount} skill(s) extracted.
                </div>
              )}
              {resumeError && <div className="mt-3 text-danger text-sm">{resumeError}</div>}
            </div>
          </div>

          <div className="flex flex-col gap-6">
            <div className="card">
              <h3 className="font-display text-base mb-1">Extracted &amp; stored skills</h3>
              <p className="text-muted text-[13px] mb-4">Only recognized technical skills are shown.</p>
              <div className="flex flex-wrap gap-2 mb-5">
                {skills.length === 0 && <span className="text-muted text-sm">No skills yet.</span>}
                {skills.map((skill) => (
                  <span key={skill.id} className="pill">
                    {skill.skill_name}
                    <span className="opacity-60 font-medium"> · {skill.source ?? "unknown"}</span>
                  </span>
                ))}
              </div>
              <form onSubmit={handleAddSkills} className="flex gap-2">
                <input
                  className="input"
                  value={newSkillsText}
                  onChange={(e) => setNewSkillsText(e.target.value)}
                  placeholder="Python, SQL, TensorFlow"
                />
                <button type="submit" disabled={addingSkills} className="btn-primary whitespace-nowrap">
                  {addingSkills ? "Adding…" : "Add"}
                </button>
              </form>
            </div>

            <div className="card">
              <h3 className="font-display text-base mb-1">Target role</h3>
              <p className="text-muted text-[13px] mb-4">Choose the role to evaluate your skills against.</p>

              <div className="flex gap-1 bg-bg p-1 rounded-lg mb-4">
                <button
                  type="button"
                  onClick={() => handleRoleModeChange("catalog")}
                  className={`flex-1 py-2 rounded-md font-semibold text-[13px] ${
                    roleMode === "catalog" ? "bg-surface shadow-sm text-accent" : "text-muted"
                  }`}
                >
                  Pick from catalog
                </button>
                <button
                  type="button"
                  onClick={() => handleRoleModeChange("custom")}
                  className={`flex-1 py-2 rounded-md font-semibold text-[13px] ${
                    roleMode === "custom" ? "bg-surface shadow-sm text-accent" : "text-muted"
                  }`}
                >
                  My role isn&apos;t listed
                </button>
              </div>

              {roleMode === "catalog" ? (
                <Field label="Target role">
                  <select className="input" value={targetRole} onChange={(e) => handleCatalogSelect(e.target.value)}>
                    <option value="">Select a role…</option>
                    {roleCategories.map((role) => (
                      <option key={role} value={role}>
                        {role}
                      </option>
                    ))}
                  </select>
                </Field>
              ) : (
                <div>
                  <Field label="Type your target role">
                    <input
                      className="input"
                      value={targetRole}
                      onChange={(e) => handleCustomRoleChange(e.target.value)}
                      placeholder="e.g. Site Reliability Engineer"
                    />
                  </Field>
                  {targetRole && (
                    <div className="mt-3 px-3.5 py-3 bg-warning-soft border border-warning/40 rounded-lg text-[12.5px] text-[#6b4a12] leading-relaxed">
                      This role isn&apos;t in our curated catalog, so best-fit scoring isn&apos;t available yet. It&apos;s
                      saved here, but &quot;Generate Recommendation&quot; stays disabled until catalog coverage
                      expands.
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <div className="text-[12px] font-semibold text-muted uppercase tracking-wide mb-1.5">{label}</div>
      {children}
    </div>
  );
}
