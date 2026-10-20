export interface Profile {
  id: number;
  user_id: number;
  name: string;
  education: string | null;
  experience_years: number | null;
  career_goal: string | null;
  preferred_roles: string[];
  preferred_location: string | null;
  github_username: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProfileInput {
  name: string;
  education?: string | null;
  experience_years?: number | null;
  career_goal?: string | null;
  preferred_roles: string[];
  preferred_location?: string | null;
  github_username?: string | null;
}

export interface Skill {
  id: number;
  user_id: number;
  skill_name: string;
  source: string | null;
  confidence: number | null;
  created_at: string;
}

export interface RankedRole {
  role: string;
  role_category?: string;
  readiness_score: number;
}

export interface MissingSkill {
  skill: string;
  fulfillment_ratio: number | null;
}

export interface Resource {
  resource_name: string;
  resource_type: "course" | "certification" | string;
  provider: string;
  skill: string;
}

export interface Job {
  title: string;
  company: string;
  location: string;
  link: string;
}

export interface PipelineResponse {
  raw_resume_text: string;
  extracted_skills: { skill: string; score: number; source?: string }[];
  user_profile: { skill_names?: string[]; [key: string]: unknown };
  ranked_roles: RankedRole[];
  missing_skills: MissingSkill[];
  genuine_match_count: number | null;
  // Headline best-fit score: ranked_roles[0].readiness_score with credit kept
  // only for genuinely matched required skills. 0..1.
  genuine_fit_score: number | null;
  _raw_skill_gaps: unknown[];
  recommended_jobs: Job[];
  recommended_courses: Resource[];
  recommended_certifications: Resource[];
  final_report: string;
  report_source: string;
  stage_errors: Record<string, string>;
  react_trace?: { iteration: number; tool_name: string; result_summary: string; forced?: boolean }[];
}

export interface CacheState {
  resume_hash: string | null;
  extractor_version: number | null;
  skills_extracted_at: string | null;
  extracted_skills_populated: boolean;
  extracted_skills_count: number | null;
  ott_results_populated: boolean;
  ott_results_size_bytes: number | null;
  ott_computed_at: string | null;
  ott_reg: number | null;
  ott_tau: number | null;
  ott_num_iters: number | null;
  would_reextract_skills: boolean;
  would_recompute_ott: boolean;
  github_fetched_username: string | null;
  github_fetch_status: string | null;
  github_data_fetched_at: string | null;
  github_skills_count: number | null;
}
