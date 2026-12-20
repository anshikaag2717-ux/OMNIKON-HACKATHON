// Advisors are not a separate backend resource: an advisor is the name in an
// intervention's assigned_to field. These helpers derive advisor names and
// caseloads from the intervention records returned by the API.
import { api } from "../api/endpoints.js";
import { useResource } from "./hooks.js";

const PAGE = 200;            // the API's maximum page size
const MAX_PAGES = 25;        // stop after 5,000 records; the page says when this happens

/** Every intervention matching params, fetched page by page. */
export async function loadAllInterventions(params, signal) {
  const items = [];
  let total = 0;
  for (let page = 0; page < MAX_PAGES; page += 1) {
    const data = await api.listInterventions({ ...params, limit: PAGE, offset: page * PAGE }, { signal });
    total = data.total;
    items.push(...data.items);
    if (items.length >= total || data.items.length === 0) break;
  }
  return { items, total, complete: items.length >= total };
}

/** Sorted, distinct advisor names found on intervention records. */
export function useAdvisorNames() {
  return useResource(async (signal) => {
    const { items } = await loadAllInterventions({}, signal);
    return [...new Set(items.map((i) => i.assigned_to).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  }, []);
}
