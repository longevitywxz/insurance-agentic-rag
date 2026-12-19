let token = "",
  current = null;
const $ = (id) => document.getElementById(id);
function message(text, error = false) {
  $("status").textContent = text;
  $("status").className = "status" + (error ? " error" : "");
}
async function api(path, data, method) {
  const response = await fetch(path, {
    method: method || (data ? "POST" : "GET"),
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: "Bearer " + token } : {}),
    },
    ...(data ? { body: JSON.stringify(data) } : {}),
  });
  let result;
  try {
    result = await response.json();
  } catch {
    throw Error("服务响应无法读取，请检查后端状态。");
  }
  if (!response.ok)
    throw Error(
      result.error?.message ||
        result.message ||
        JSON.stringify(result.detail || result),
    );
  return result;
}
async function login(register = false) {
  try {
    const body = {
      username: $("username").value,
      password: $("password").value,
    };
    if (register) body.email = "demo@example.invalid";
    const result = await api(
      "/api/auth/" + (register ? "register" : "login"),
      body,
    );
    token = result.token;
    $("account").textContent = "已登录 " + body.username;
    message("可以开始。令牌只保存在当前页面内存中。");
  } catch (e) {
    message(e.message, true);
  }
}
$("login").onclick = () => login();
$("register")?.addEventListener("click", () => login(true));
document.querySelectorAll(".example").forEach(
  (b) =>
    (b.onclick = () => {
      $("question").value = b.dataset.text;
    }),
);
function textFor(data) {
  const run = data.run || data;
  return (
    run.answer ||
    data.messages?.at(-1)?.content ||
    data.messages?.at(-1)?.answer ||
    "已处理，请展开执行详情查看结果。"
  );
}
function render(data) {
  current = data;
  $("result").textContent = textFor(data);
  $("raw").textContent = JSON.stringify(data, null, 2);
  const refs = data.run?.evidence || data.evidence || [];
  $("sources").replaceChildren();
  for (const ref of refs) {
    const el = document.createElement("div");
    el.className = "source";
    el.textContent =
      (ref.title || ref.sourceId || ref.id || "原文依据") +
      "\n" +
      (ref.excerpt || ref.quote || ref.text || ref.content || ref.action || "");
    $("sources").append(el);
  }
}
$("send").onclick = async () => {
  if (!token) {
    message("请先登录。首次使用请创建本地账号。", true);
    return;
  }
  if (!$("question").value.trim()) {
    message("请描述你的问题。", true);
    return;
  }
  $("send").disabled = true;
  $("sources").replaceChildren();
  try {
    const thread = await api("/api/insurance/threads", { title: "条款咨询" });
    const body = {
      requestId: crypto.randomUUID(),
      revision: thread.revision,
      context: {
        question: $("question").value,
        productId: "TEACH-MED-01",
        productVersion: $("version").value,
        claimType: "inpatient",
        live: $("live").checked,
      },
    };
    message("正在查找当前版本依据…");
    const data = await api(
      "/api/insurance/threads/" + thread.id + "/messages",
      body,
    );
    render(data);
    message("已返回结果。请核对依据和适用条件。");
    $("send").disabled = false;
  } catch (e) {
    message(e.message, true);
    $("send").disabled = false;
  }
};
$("trace").onclick = async () => {
  try {
    let path;
    if (current?.id) path = "/api/insurance/threads/" + current.id + "/trace";
    if (!path) return;
    const data = await api(path);
    $("raw").textContent = JSON.stringify(data, null, 2);
    $("details").open = true;
  } catch (e) {
    message(e.message, true);
  }
};

$("importMaterials").onclick = async () => {
  if (!token) {
    message("请先登录。", true);
    return;
  }
  try {
    message("正在导入教学资料…");
    const data = await api("/api/insurance/knowledge/import", {});
    message(
      "教学资料导入完成，共 " + data.sources.length + " 份，可以开始咨询。",
    );
  } catch (e) {
    message(e.message, true);
  }
};
