from app.services.skill_resources import get_resource_for_skill, get_resources_for_missing_skills

# (a) Fabrication guard: a skill genuinely absent from skill_resources.csv
# must return None, never a guessed/synthesized resource.
UNMAPPED_SKILL = "totally-made-up-skill-not-in-any-resource-mapping"

# (b) Wiring guard: known mapped skills, exact-match and O*NET-verbose-name
# fallback-match, must return their real, expected resource -- catches a
# skill-name key mismatch silently dropping a real mapping, which (a) alone
# can't catch since a lookup table can't fabricate by construction.
KNOWN_EXACT_MATCHES = {
    "kubernetes": "Certified Kubernetes Administrator (CKA)",
    "docker": "Docker Certified Associate (DCA)",
    "python": "PCEP - Certified Entry-Level Python Programmer",
}

# Raw O*NET-style verbose skill strings that should still resolve via the
# whole-token fallback match, not exact match.
KNOWN_FALLBACK_MATCHES = {
    "Cascading style sheets CSS": "css",
    "Amazon Web Services AWS software": "aws",
    "C# programming": "c#",
}

# Substrings that must NOT falsely trigger a short key's fallback match --
# regression guard for the word-boundary logic itself (e.g. "go" must not
# match inside "algorithm", "java" must not match inside "javascript").
# Each left-hand string is deliberately NOT its own exact-match entry in
# skill_resources.csv, so this genuinely exercises the fallback path rather
# than short-circuiting on an unrelated exact match of its own.
FALSE_POSITIVE_CHECKS = [
    ("algorithm design", "go"),
    ("javascript developer", "java"),
    ("google analytics", "go"),
]


def main() -> None:
    all_passed = True

    print("=" * 70)
    print("(a) FABRICATION GUARD: unmapped skill returns None")
    print("=" * 70)
    result = get_resource_for_skill(UNMAPPED_SKILL)
    ok = result is None
    all_passed &= ok
    print(f"  get_resource_for_skill({UNMAPPED_SKILL!r}) = {result}  -> {'PASSED' if ok else 'FAILED'}")
    print()

    print("=" * 70)
    print("(b) WIRING GUARD: known exact-match skills return their expected resource")
    print("=" * 70)
    for skill, expected_name in KNOWN_EXACT_MATCHES.items():
        resource = get_resource_for_skill(skill)
        ok = resource is not None and resource["resource_name"] == expected_name
        all_passed &= ok
        print(f"  {skill!r:<12} -> {resource['resource_name'] if resource else None!r}  "
              f"(expected {expected_name!r})  -> {'PASSED' if ok else 'FAILED'}")
    print()

    print("=" * 70)
    print("(b) WIRING GUARD: O*NET-verbose skill strings resolve via fallback match")
    print("=" * 70)
    for raw_skill, expected_key in KNOWN_FALLBACK_MATCHES.items():
        resource = get_resource_for_skill(raw_skill)
        expected_resource = get_resource_for_skill(expected_key)
        ok = (
            resource is not None
            and expected_resource is not None
            and resource["resource_name"] == expected_resource["resource_name"]
        )
        all_passed &= ok
        print(f"  {raw_skill!r:<40} -> {resource['resource_name'] if resource else None!r}  -> {'PASSED' if ok else 'FAILED'}")
    print()

    print("=" * 70)
    print("REGRESSION: short keys must not false-positive on longer words")
    print("=" * 70)
    for text, key in FALSE_POSITIVE_CHECKS:
        resource = get_resource_for_skill(text)
        key_resource = get_resource_for_skill(key)
        # A false positive would mean `text` incorrectly picked up `key`'s
        # resource. It's only a real failure if `text` has no OTHER
        # legitimate mapped resource of its own (none of these three do).
        false_positive = (
            resource is not None
            and key_resource is not None
            and resource["resource_name"] == key_resource["resource_name"]
        )
        ok = not false_positive
        all_passed &= ok
        print(f"  {text!r:<25} vs key {key!r:<6} matched={resource}  -> {'PASSED' if ok else 'FAILED (false positive)'}")
    print()

    print("=" * 70)
    print("get_resources_for_missing_skills(): worst-first, deduplicated, capped")
    print("=" * 70)
    missing_skills = [
        {"skill": "kubernetes", "fulfillment_ratio": 0.60},
        {"skill": "text classification", "fulfillment_ratio": 0.65},
        {"skill": "named entity recognition", "fulfillment_ratio": 0.70},  # same course as above
        {"skill": UNMAPPED_SKILL, "fulfillment_ratio": 0.75},
        {"skill": "docker", "fulfillment_ratio": 0.80},
    ]
    resources = get_resources_for_missing_skills(missing_skills, limit=5)
    for r in resources:
        print(f"  {r['skill']:<25} -> {r['resource_name']} ({r['provider']})")
    dedup_ok = len(resources) == len({r["resource_name"] for r in resources})
    skips_unmapped_ok = not any(r["skill"] == UNMAPPED_SKILL for r in resources)
    all_passed &= dedup_ok and skips_unmapped_ok
    print(f"  no duplicate resource names: {dedup_ok}")
    print(f"  unmapped skill correctly skipped (not fabricated): {skips_unmapped_ok}")

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"All checks passed: {all_passed}")


if __name__ == "__main__":
    main()
