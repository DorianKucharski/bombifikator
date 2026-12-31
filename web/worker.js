const KEY_COOKIE = "bombifikator_key";
const ONE_YEAR_SECONDS = 365 * 24 * 60 * 60;

function presentedKey(request) {
  const cookies = (request.headers.get("cookie") ?? "").split(/;\s*/);
  const entry = cookies.find((cookie) => cookie.startsWith(`${KEY_COOKIE}=`));
  return entry ? decodeURIComponent(entry.slice(KEY_COOKIE.length + 1)) : "";
}

function askBackend(env, path, key, init = {}) {
  const headers = new Headers({ authorization: `Bearer ${key}` });
  if (init.contentType) headers.set("content-type", init.contentType);
  return fetch(new URL(path, env.BACKEND_URL), { method: init.method ?? "GET", body: init.body, headers });
}

async function enter(request, env) {
  const { key } = await request.json().catch(() => ({}));
  if (typeof key !== "string" || !/^[\w-]{20,}$/.test(key)) return new Response(null, { status: 401 });
  const answer = await askBackend(env, "/api/pod", key);
  if (!answer.ok) return new Response(null, { status: answer.status });
  const cookie = `${KEY_COOKIE}=${encodeURIComponent(key)}; Path=/; Max-Age=${ONE_YEAR_SECONDS}; HttpOnly; Secure; SameSite=Strict`;
  return new Response(null, { status: 204, headers: { "set-cookie": cookie } });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/enter" && request.method === "POST") return enter(request, env);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    return askBackend(env, url.pathname + url.search, presentedKey(request), {
      method: request.method,
      body: request.body,
      contentType: request.headers.get("content-type"),
    });
  },
};
