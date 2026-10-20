const ROLE_KEY = "cgc_target_role";
const ROLE_IS_CATALOG_KEY = "cgc_target_role_is_catalog";

export function getStoredTargetRole(): { role: string | null; isCatalog: boolean } {
  if (typeof window === "undefined") return { role: null, isCatalog: false };
  return {
    role: window.localStorage.getItem(ROLE_KEY),
    isCatalog: window.localStorage.getItem(ROLE_IS_CATALOG_KEY) === "true",
  };
}

export function setStoredTargetRole(role: string | null, isCatalog: boolean) {
  if (typeof window === "undefined") return;
  if (role) {
    window.localStorage.setItem(ROLE_KEY, role);
  } else {
    window.localStorage.removeItem(ROLE_KEY);
  }
  window.localStorage.setItem(ROLE_IS_CATALOG_KEY, String(isCatalog));
}
