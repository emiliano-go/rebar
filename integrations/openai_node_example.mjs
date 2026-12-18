// rebar through the official OpenAI Node SDK.
//   npm install openai
//   REBAR_API_KEY=choose-something node integrations/openai_node_example.mjs
// The server is the OpenAI-compatible rebar API (default http://127.0.0.1:8791/v1).
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.REBAR_BASE_URL || "http://127.0.0.1:8791/v1",
  apiKey: process.env.REBAR_API_KEY || "local",
});
const model = process.env.REBAR_MODEL || "rebar";

async function plain(message) {
  const r = await client.chat.completions.create({
    model,
    messages: [{ role: "user", content: message }],
  });
  return r.choices[0].message.content;
}

async function streaming(message) {
  const stream = await client.chat.completions.create({
    model,
    messages: [{ role: "user", content: message }],
    stream: true,
  });
  let out = "";
  for await (const chunk of stream) {
    const choice = chunk.choices?.[0];
    if (!choice) continue; // optional usage frame
    const reasoning = choice.delta?.reasoning_content;
    if (reasoning) process.stderr.write(reasoning);
    if (choice.delta?.content) out += choice.delta.content;
  }
  return out;
}

async function confirmFlow() {
  const history = [{ role: "user", content: "add milk to my shopping list" }];
  let r = await client.chat.completions.create({ model, messages: history });
  console.log("turn 1:", r.choices[0].message.content);

  history.push(
    { role: "assistant", content: r.choices[0].message.content || "" },
    { role: "user", content: "remove the milk from my shopping list" },
  );
  r = await client.chat.completions.create({ model, messages: history });
  console.log("turn 2:", r.choices[0].message.content);

  // The pending gate is per session; the session id defaults to a hash of
  // the first user message, so the replayed prefix must stay stable.
  history.push(
    { role: "assistant", content: r.choices[0].message.content || "" },
    { role: "user", content: "confirm" },
  );
  r = await client.chat.completions.create({ model, messages: history });
  console.log("turn 3:", r.choices[0].message.content);
}

try {
  if (process.argv.includes("--stream")) {
    console.log(await streaming("hello"));
  } else if (process.argv.includes("--confirm-flow")) {
    await confirmFlow();
  } else {
    console.log(await plain("hello"));
  }
} catch (err) {
  // 401 bad key, 400 bad shape, 429 rate limit, 503 busy, ...
  console.error(`HTTP ${err.status ?? "?"}: ${err.message}`);
  process.exitCode = 1;
}
