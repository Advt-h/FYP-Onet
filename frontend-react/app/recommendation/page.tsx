"use client";

import { useEffect, useMemo, useState } from "react";
import Nav from "@/components/Nav";
import { useRequireAuth } from "@/lib/use-require-auth";
import ReactMarkdown, { type Components } from "react-markdown";
import { ApiError, getCacheState, runPipeline } from "@/lib/api";
import type { PipelineResponse } from "@/lib/types";
import { getStoredTargetRole } from "@/lib/target-role";

interface Recommendation {
  role: string;
  matchScore: number | null;
  missingSkills: { skill: string; fulfillmentRatio: number | null }[];
  courses: PipelineResponse["recommended_courses"];
  certifications: PipelineResponse["recommended_certifications"];
  jobs: PipelineResponse["recommended_jobs"];
  matchedCount: number | null;
  rawScore: number | null;
  requiredCount: number | null;
  noCatalogSkillData: boolean;
  finalReport: string;
  reportSource: string;
  githubSkills: string[];
  githubError: string | undefined;
}

function toRecommendation(data: PipelineResponse): Recommendation | null {
  const top = data.ranked_roles[0];
  if (!top) return null;
  const rawGaps = data._raw_skill_gaps || [];
  return {
    role: top.role,
    // Genuine matches only -- see genuine_fit_score_from_solution() in the
    // backend. Falls back to the raw score for a backend that predates it.
    matchScore: data.genuine_fit_score ?? top.readiness_score,
    rawScore: top.readiness_score,
    missingSkills: (data.missing_skills || []).slice(0, 10).map((g) => ({
      skill: g.skill,
      fulfillmentRatio: g.fulfillment_ratio,
    })),
    courses: data.recommended_courses || [],
    certifications: data.recommended_certifications || [],
    jobs: data.recommended_jobs || [],
    matchedCount: data.genuine_match_count,
    requiredCount: rawGaps.length || null,
    noCatalogSkillData: Boolean(data.ranked_roles.length) && rawGaps.length === 0,
    finalReport: data.final_report || "",
    reportSource: data.report_source || "",
    githubSkills: (data.extracted_skills || []).filter((s) => s.source === "github").map((s) => s.skill),
    githubError: data.stage_errors?.enrich_with_github_skills,
  };
}

export default function RecommendationPage() {
  const token = useRequireAuth();

  const [targetRole, setTargetRole] = useState<string | null>(null);
  const [isCatalogRole, setIsCatalogRole] = useState(false);
  const [hasCachedSkills, setHasCachedSkills] = useState<boolean | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recommendation, setRecommendation] = useState<Recommendation | null>(null);
  const [previousRecommendation, setPreviousRecommendation] = useState<Recommendation | null>(null);
  const [githubOpen, setGithubOpen] = useState(false);

  useEffect(() => {
    if (!token) return;
    const stored = getStoredTargetRole();
    setTargetRole(stored.role);
    setIsCatalogRole(stored.isCatalog);

    getCacheState(token)
      .then((state) => setHasCachedSkills(Boolean(state.extracted_skills_populated && state.resume_hash)))
      .catch(() => setHasCachedSkills(false));
  }, [token]);

  const diff = useMemo(() => {
    if (!previousRecommendation || !recommendation) return null;
    if (previousRecommendation.role !== recommendation.role) return null;

    const prevMissing = new Set(previousRecommendation.missingSkills.map((s) => s.skill));
    const newMissing = new Set(recommendation.missingSkills.map((s) => s.skill));
    const resolved = [...prevMissing].filter((s) => !newMissing.has(s));
    const newlyMissing = [...newMissing].filter((s) => !prevMissing.has(s));

    let scoreDelta: number | null = null;
    if (previousRecommendation.matchScore !== null && recommendation.matchScore !== null) {
      scoreDelta = (recommendation.matchScore - previousRecommendation.matchScore) * 100;
    }

    if ((scoreDelta === null || Math.abs(scoreDelta) < 0.001) && !resolved.length && !newlyMissing.length) return null;

    return { scoreDelta, resolved, newlyMissing, missingBefore: prevMissing.size, missingAfter: newMissing.size };
  }, [previousRecommendation, recommendation]);

  if (!token) return null;

  async function handleGenerate(forceGithubRefresh: boolean) {
    if (!targetRole) return;
    setError(null);
    setLoading(true);
    try {
      const data = await runPipeline(token as string, { file: null, targetRole, forceGithubRefresh });
      const next = toRecommendation(data);
      if (!next) {
        setPreviousRecommendation(null);
        setRecommendation(null);
        setError("No recommendations found for that role selection.");
      } else {
        setPreviousRecommendation(recommendation);
        setRecommendation(next);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not generate recommendation");
    } finally {
      setLoading(false);
    }
  }

  function formatScore(score: number | null) {
    if (score === null) return null;
    const value = score <= 1 ? score * 100 : score;
    return value.toFixed(1);
  }

  return (
    <div className="min-h-screen bg-bg">
      <Nav />

      <div className="max-w-[1120px] mx-auto px-10 pt-9 pb-16 flex flex-col gap-5">
        <div className="flex items-start justify-between gap-6 flex-wrap">
          <div>
            <h1 className="font-display text-2xl">Recommendation</h1>
            <p className="text-muted text-sm mt-1">
              Evaluating: <strong className="text-text">{targetRole ?? "no role selected"}</strong>
            </p>
          </div>
          <div className="flex gap-2.5">
            <button className="btn-ghost" disabled={!isCatalogRole || loading} onClick={() => handleGenerate(true)}>
              Resync GitHub &amp; Regenerate
            </button>
            <button className="btn-primary" disabled={!isCatalogRole || loading} onClick={() => handleGenerate(false)}>
              {loading ? "Generating…" : "Generate recommendation"}
            </button>
          </div>
        </div>

        {hasCachedSkills === false && (
          <div className="card border-warning/40 bg-warning-soft text-[13.5px]">
            Upload your resume on the Onboarding page first.
          </div>
        )}
        {!targetRole && (
          <div className="card border-warning/40 bg-warning-soft text-[13.5px]">
            Choose a target role on the Onboarding page first.
          </div>
        )}
        {targetRole && !isCatalogRole && (
          <div className="card border-warning/40 bg-warning-soft text-[13.5px]">
            Best-fit scoring is only available for roles in our curated catalog right now. Go back to Onboarding and
            pick a catalog role.
          </div>
        )}
        {error && <div className="card border-danger/40 bg-danger-soft text-[13.5px] text-danger">{error}</div>}

        {diff && (
          <div className="card bg-accent-soft/40 border-accent-soft">
            <div className="font-display font-semibold text-sm mb-2">What changed since your last recommendation</div>
            <div className="text-[13.5px] text-muted mb-1.5">
              {diff.scoreDelta !== null && (
                <>
                  Best fit score {diff.scoreDelta >= 0 ? "up" : "down"} {Math.abs(diff.scoreDelta).toFixed(3)} points ·{" "}
                </>
              )}
              Missing skills: {diff.missingBefore} → {diff.missingAfter}
            </div>
            {diff.resolved.length > 0 && <div className="text-success text-[13.5px]">Resolved: {diff.resolved.join(", ")}</div>}
            {diff.newlyMissing.length > 0 && (
              <div className="text-[13.5px]">Newly showing as missing: {diff.newlyMissing.join(", ")}</div>
            )}
          </div>
        )}

        {recommendation && (
          <>
            <div className="card">
              <div className="flex items-center justify-between flex-wrap gap-6">
                <div>
                  <div className="text-[12.5px] font-semibold text-muted uppercase tracking-wide mb-2">
                    Recommended career track
                  </div>
                  <div className="font-display font-bold text-[26px] mb-1.5">{recommendation.role}</div>
                  <div className="text-[13.5px] text-muted max-w-md">
                    Optimal-transport fit score that only counts required skills one of your skills genuinely
                    matches — not an absolute readiness percentage.
                  </div>
                </div>

                {recommendation.noCatalogSkillData ? (
                  <div className="text-warning text-sm max-w-xs">
                    This role doesn&apos;t have enough skill data in our catalog yet to generate a best-fit score.
                  </div>
                ) : (
                  <div className="flex items-center gap-5">
                    <div className="flex flex-col items-center gap-1">
                      <ScoreRing score={formatScore(recommendation.matchScore)} />
                      {recommendation.rawScore !== null && recommendation.rawScore !== recommendation.matchScore && (
                        <div
                          className="text-[11.5px] text-muted text-center leading-tight"
                          title="Before removing credit for skills that only scored through many weak, indirect matches"
                        >
                          {formatScore(recommendation.rawScore)}% before
                          <br />
                          genuine-match filter
                        </div>
                      )}
                    </div>
                    {recommendation.matchedCount !== null && recommendation.requiredCount !== null && (
                      <div>
                        <div className="font-display font-bold text-xl">
                          {recommendation.matchedCount} of {recommendation.requiredCount}
                        </div>
                        <div className="text-[12.5px] text-muted leading-tight">
                          required skills
                          <br />
                          directly matched
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="card">
              <div className="flex items-center justify-between mb-1.5">
                <h3 className="font-display text-base">Missing skills</h3>
                <div className="text-[12.5px] text-muted">Sorted with the least-covered skills first</div>
              </div>
              <div className="flex flex-wrap gap-2.5 mt-3.5">
                {recommendation.missingSkills.length === 0 && (
                  <span className="text-muted text-sm">No missing skills found.</span>
                )}
                {recommendation.missingSkills.map((gap) => {
                  const partial = gap.fulfillmentRatio !== null && gap.fulfillmentRatio >= 0.5;
                  return (
                    <span
                      key={gap.skill}
                      className={`rounded-full px-3.5 py-1.5 text-[13px] font-semibold inline-flex items-center gap-1.5 border ${
                        partial
                          ? "bg-warning-soft text-[#6b4a12] border-warning/40"
                          : "bg-danger-soft text-[#8a3722] border-danger/40"
                      }`}
                    >
                      {gap.skill}
                      <span className="opacity-75 font-medium text-[11.5px]">
                        {partial ? "partially covered" : "largely missing"}
                      </span>
                    </span>
                  );
                })}
              </div>
            </div>

            <div className="card cursor-pointer" onClick={() => setGithubOpen(!githubOpen)}>
              <div className="flex items-center justify-between">
                <div className="font-semibold text-sm">Skills from GitHub ({recommendation.githubSkills.length})</div>
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  style={{ transform: githubOpen ? "rotate(180deg)" : "rotate(0deg)" }}
                >
                  <path d="M6 9l6 6 6-6" stroke="#6B6B76" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
              {githubOpen && (
                <div className="mt-3.5 pt-3.5 border-t border-border text-[13.5px] text-muted leading-relaxed">
                  {recommendation.githubError ? (
                    <span className="text-warning">GitHub sync failed: {recommendation.githubError}</span>
                  ) : recommendation.githubSkills.length ? (
                    <>
                      Skills GitHub added beyond what your resume already covered.
                      <div className="mt-2 font-semibold text-text">{recommendation.githubSkills.join(", ")}</div>
                    </>
                  ) : (
                    "No additional skills found from GitHub for this run."
                  )}
                </div>
              )}
            </div>

            {(recommendation.courses.length > 0 || recommendation.certifications.length > 0) && (
              <div className="card">
                <h3 className="font-display text-base mb-1">Recommended certifications &amp; courses</h3>
                <p className="text-muted text-[13px] mb-4">Based on your top missing skills for this role.</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {[...recommendation.certifications, ...recommendation.courses].map((res, i) => (
                    <div key={i} className="p-3.5 bg-bg rounded-lg border border-border">
                      <div className="font-semibold text-sm mb-1">{res.resource_name}</div>
                      <div className="text-[12.5px] text-muted">
                        {res.resource_type === "certification" ? "Certification" : "Course"} · {res.provider} · for{" "}
                        {res.skill}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="card">
              <h3 className="font-display text-base mb-4">Live job listings</h3>
              <div className="flex flex-col gap-3">
                {recommendation.jobs.length === 0 && <span className="text-muted text-sm">No live job listings were found for this role.</span>}
                {recommendation.jobs.map((job, i) => (
                  <div key={i} className="flex items-center justify-between p-3.5 bg-bg rounded-lg border border-border">
                    <div>
                      <div className="font-semibold text-sm mb-0.5">{job.title}</div>
                      <div className="text-[12.5px] text-muted">
                        {job.company} · {job.location}
                      </div>
                    </div>
                    <a href={job.link} target="_blank" rel="noreferrer" className="text-accent text-[13px] font-semibold">
                      View job →
                    </a>
                  </div>
                ))}
              </div>
            </div>

            {recommendation.finalReport && (
              <div className="card border-accent-soft">
                <h3 className="font-display text-base mb-3">
                  {recommendation.reportSource === "groq" || recommendation.reportSource === "ollama"
                    ? "AI career readiness report"
                    : "Career readiness report"}
                </h3>
                {/* Markdown, not HTML: Groq returns ## headings, - bullets and
                    **bold**; the Ollama/template fallbacks return plain text,
                    which renders as-is. react-markdown also escapes any raw HTML,
                    so text from scraped job titles can't inject markup -- the
                    dangerouslySetInnerHTML it replaces did neither. */}
                <div className="text-[14.5px] leading-relaxed border-l-2 border-accent-soft pl-4">
                  <ReactMarkdown components={REPORT_COMPONENTS}>{recommendation.finalReport}</ReactMarkdown>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

// `node` is react-markdown's syntax-tree node; it must not be spread onto a DOM
// element, or React warns about an unknown attribute.
const REPORT_COMPONENTS: Components = {
  h1: ({ node, ...props }) => <h3 className="font-display font-semibold text-[15px] mt-4 mb-1.5 first:mt-0" {...props} />,
  h2: ({ node, ...props }) => <h3 className="font-display font-semibold text-[15px] mt-4 mb-1.5 first:mt-0" {...props} />,
  h3: ({ node, ...props }) => <h4 className="font-semibold text-[14px] mt-3 mb-1" {...props} />,
  p: ({ node, ...props }) => <p className="mb-2" {...props} />,
  ul: ({ node, ...props }) => <ul className="list-disc pl-5 mb-2 space-y-0.5" {...props} />,
  ol: ({ node, ...props }) => <ol className="list-decimal pl-5 mb-2 space-y-0.5" {...props} />,
  strong: ({ node, ...props }) => <strong className="font-semibold text-text" {...props} />,
  a: ({ node, ...props }) => <a className="text-accent font-semibold" target="_blank" rel="noreferrer" {...props} />,
};

function ScoreRing({ score }: { score: string | null }) {
  const numeric = score ? Number(score) : 0;
  const circumference = 2 * Math.PI * 46;
  const offset = circumference * (1 - numeric / 100);

  return (
    <svg width="110" height="110" viewBox="0 0 110 110">
      <circle cx="55" cy="55" r="46" fill="none" stroke="#E4E4EA" strokeWidth="10" />
      <circle
        cx="55"
        cy="55"
        r="46"
        fill="none"
        stroke="#4F5FD6"
        strokeWidth="10"
        strokeLinecap="round"
        strokeDasharray={circumference}
        strokeDashoffset={offset}
        transform="rotate(-90 55 55)"
      />
      <text x="55" y="51" textAnchor="middle" fontFamily="Lexend" fontWeight={700} fontSize="20" fill="#24242B">
        {score ? `${score}%` : "—"}
      </text>
      <text x="55" y="68" textAnchor="middle" fontFamily="Public Sans" fontSize="10" fill="#6B6B76">
        best fit
      </text>
    </svg>
  );
}
