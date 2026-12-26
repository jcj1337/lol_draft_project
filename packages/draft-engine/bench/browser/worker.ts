import { loadModel, type Draft, type Slot } from "../../src/index.ts";

interface Request {
  url: string;
  draft: Draft;
  slot: Slot;
}

self.onmessage = async (event: MessageEvent<Request>) => {
  const t0 = performance.now();
  const bytes = await (await fetch(event.data.url, { cache: "no-store" })).arrayBuffer();
  const model = await loadModel(bytes, { verify: true });
  const loadMs = performance.now() - t0;
  const candidates = model.candidates(event.data.draft, event.data.slot);
  postMessage({ loadMs, logOdds: model.logOdds(event.data.draft), candidates }, { transfer: [candidates.buffer] });
};
