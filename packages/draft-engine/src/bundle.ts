/**
 * The browser bundle written by src/engine/bundle.py: 8 magic bytes "LOLDRAFT", the container version and the header
 * length as little-endian u32, the header as UTF-8 JSON, the sections from the next 64-byte boundary, each 64-byte
 * aligned, and the SHA-256 of everything before it in the last 32 bytes.
 */
import { ROLES, type Role } from "./draft.ts";

export const CONTAINER = 1;
const MAGIC = "LOLDRAFT";
const ALIGN = 64;
const DIGEST = 32;

export type ModelKind = "pairwise";
export const MODEL_KINDS: readonly ModelKind[] = ["pairwise"];

export interface Champion {
  readonly code: number;
  readonly riotId: number | null;
  readonly key: string;
  readonly name: string;
}

export interface RolePair {
  readonly first: Role;
  readonly second: Role;
  readonly enemy: boolean;
}

export interface BundleHeader {
  readonly container: number;
  readonly kind: ModelKind;
  readonly version: string;
  readonly source: { readonly format: number; readonly manifestSha256: string; readonly model: string; readonly status: string; readonly createdAt: string };
  readonly champions: readonly Champion[];
  readonly patches: readonly string[];
  readonly servers: readonly string[];
  readonly rolePairs: readonly RolePair[];
  readonly baseline: { readonly logOddsByServer: readonly number[]; readonly unknownServer: number };
  readonly slope: number;
  readonly penalties: { readonly strength: number; readonly pair: readonly number[] };
  readonly limits: string;
  readonly gauge: string;
}

/** The decoded bundle: its header and zero-copy views of its four tables, row-major as the header's shapes say. */
export interface Bundle {
  readonly header: BundleHeader;
  readonly bytes: number;
  /** (patches, 5 roles, K) */
  readonly strength: Float32Array;
  /** (role pairs, K, K) for a format-1 source, (patches, role pairs, K, K) for format 2 */
  readonly pairs: Float32Array;
  readonly pairsPerPatch: boolean;
  /** (patches, 5 roles, K) */
  readonly strengthSupport: Uint32Array;
  /** (role pairs, K, K) */
  readonly support: Uint32Array;
}

export class BundleError extends Error {
  override name = "BundleError";
}

function align(n: number): number {
  return Math.ceil(n / ALIGN) * ALIGN;
}

function bytesOf(input: ArrayBuffer | ArrayBufferView): Uint8Array {
  const view = input instanceof ArrayBuffer ? new Uint8Array(input) : new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  return view.byteOffset % 4 === 0 ? view : view.slice();
}

type Json = Record<string, unknown>;

function isObject(x: unknown): x is Json {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function field<T>(o: Json, key: string, check: (x: unknown) => x is T, what: string): T {
  const v = o[key];
  if (!check(v)) throw new BundleError(`header field ${key} is not ${what}`);
  return v;
}

const isString = (x: unknown): x is string => typeof x === "string";
const isNumber = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const isInteger = (x: unknown): x is number => Number.isInteger(x);
const isBoolean = (x: unknown): x is boolean => typeof x === "boolean";
const isArray = (x: unknown): x is unknown[] => Array.isArray(x);
const isRole = (x: unknown): x is Role => typeof x === "string" && (ROLES as readonly string[]).includes(x);
const isKind = (x: unknown): x is ModelKind => typeof x === "string" && (MODEL_KINDS as readonly string[]).includes(x);
const listOf = <T>(check: (x: unknown) => x is T) => (x: unknown): x is T[] => Array.isArray(x) && x.every(check);

interface Section {
  name: string;
  dtype: "f32" | "u32";
  shape: number[];
  offset: number;
  length: number;
}

function parseSection(x: unknown): Section {
  if (!isObject(x)) throw new BundleError("a section is not an object");
  const dtype = field(x, "dtype", isString, "a string");
  if (dtype !== "f32" && dtype !== "u32") throw new BundleError(`section dtype ${dtype} is unknown`);
  return {
    name: field(x, "name", isString, "a string"),
    dtype,
    shape: field(x, "shape", listOf(isInteger), "a list of integers"),
    offset: field(x, "offset", isInteger, "an integer"),
    length: field(x, "length", isInteger, "an integer"),
  };
}

function parseHeader(x: unknown): { header: BundleHeader; sections: Section[] } {
  if (!isObject(x)) throw new BundleError("the header is not a JSON object");
  const source = field(x, "source", isObject, "an object");
  const baseline = field(x, "baseline", isObject, "an object");
  const penalties = field(x, "penalties", isObject, "an object");
  const roles = field(x, "roles", listOf(isString), "a list of strings");
  if (roles.join() !== ROLES.join()) throw new BundleError(`roles must be ${ROLES.join(", ")}`);
  const champions = field(x, "champions", isArray, "a list").map((c, i): Champion => {
    if (!isObject(c)) throw new BundleError("a champion is not an object");
    const code = field(c, "code", isInteger, "an integer");
    if (code !== i) throw new BundleError(`champion ${i} has code ${code}`);
    const riotId = c["riot_id"];
    return { code, riotId: isInteger(riotId) ? riotId : null, key: field(c, "key", isString, "a string"), name: field(c, "name", isString, "a string") };
  });
  const rolePairs = field(x, "role_pairs", isArray, "a list").map((rp): RolePair => {
    if (!isObject(rp)) throw new BundleError("a role pair is not an object");
    return { first: field(rp, "first", isRole, "a role"), second: field(rp, "second", isRole, "a role"), enemy: field(rp, "enemy", isBoolean, "a boolean") };
  });
  const servers = field(x, "servers", listOf(isString), "a list of strings");
  const header: BundleHeader = {
    container: field(x, "container", isInteger, "an integer"),
    kind: field(x, "kind", isKind, `one of ${MODEL_KINDS.join(", ")}`),
    version: field(x, "version", isString, "a string"),
    source: {
      format: field(source, "format", isInteger, "an integer"),
      manifestSha256: field(source, "manifest_sha256", isString, "a string"),
      model: field(source, "model", isString, "a string"),
      status: field(source, "status", isString, "a string"),
      createdAt: field(source, "created_at", isString, "a string"),
    },
    champions,
    patches: field(x, "patches", listOf(isString), "a list of strings"),
    servers,
    rolePairs,
    baseline: {
      logOddsByServer: field(baseline, "log_odds_by_server", listOf(isNumber), "a list of numbers"),
      unknownServer: field(baseline, "unknown_server", isNumber, "a number"),
    },
    slope: field(x, "slope", isNumber, "a number"),
    penalties: {
      strength: field(penalties, "strength", isNumber, "a number"),
      pair: field(penalties, "pair", listOf(isNumber), "a list of numbers"),
    },
    limits: field(x, "limits", isString, "a string"),
    gauge: field(x, "gauge", isString, "a string"),
  };
  if (header.baseline.logOddsByServer.length !== servers.length) throw new BundleError("the baseline does not have one value per server");
  if (header.penalties.pair.length !== rolePairs.length) throw new BundleError("the penalties do not have one value per role pair");
  if (!(header.slope > 0)) throw new BundleError(`the slope ${header.slope} is not positive`);
  const sections = field(x, "sections", isArray, "a list").map(parseSection);
  return { header, sections };
}

/**
 * Reads a bundle's header and makes typed-array views of its tables without copying them (unless the bytes sit at an
 * offset that is not a multiple of 4). Checks the magic bytes, the container version, the header and every section's
 * dtype, shape and bounds. It does not check the SHA-256: verifyBundle() does, asynchronously.
 */
export function decodeBundle(input: ArrayBuffer | ArrayBufferView): Bundle {
  if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) throw new BundleError("this platform is big-endian; bundles are little-endian");
  const bytes = bytesOf(input);
  if (bytes.length < 16 + DIGEST || new TextDecoder().decode(bytes.subarray(0, 8)) !== MAGIC) {
    throw new BundleError("not a model bundle: the magic bytes are missing");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const container = dv.getUint32(8, true);
  if (container !== CONTAINER) throw new BundleError(`bundle container ${container}; this code reads ${CONTAINER}`);
  const length = dv.getUint32(12, true);
  if (16 + length > bytes.length - DIGEST) throw new BundleError("the header runs past the end of the bundle");
  let raw: unknown;
  try {
    raw = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(16, 16 + length)));
  } catch (e) {
    throw new BundleError(`the header is not JSON: ${String(e)}`);
  }
  const { header, sections } = parseHeader(raw);
  const P = header.patches.length, K = header.champions.length, G = header.rolePairs.length;
  const start = align(16 + length), end = bytes.length - DIGEST;
  const byName = new Map(sections.map((s) => [s.name, s]));
  const view = <A extends Float32Array | Uint32Array>(name: string, dtype: "f32" | "u32", shapes: number[][], make: (b: ArrayBufferLike, o: number, n: number) => A) => {
    const s = byName.get(name);
    if (!s) throw new BundleError(`the bundle has no section ${name}`);
    if (s.dtype !== dtype) throw new BundleError(`section ${name} has dtype ${s.dtype}, expected ${dtype}`);
    if (!shapes.some((shape) => shape.join() === s.shape.join())) throw new BundleError(`section ${name} has shape ${s.shape.join("×")}`);
    const n = s.shape.reduce((a, b) => a * b, 1);
    const lo = start + s.offset;
    if (s.offset % ALIGN !== 0 || s.length !== 4 * n || lo + s.length > end) throw new BundleError(`section ${name} lies outside the bundle`);
    return { array: make(bytes.buffer, bytes.byteOffset + lo, n), rank: s.shape.length };
  };
  const f32 = (b: ArrayBufferLike, o: number, n: number) => new Float32Array(b, o, n);
  const u32 = (b: ArrayBufferLike, o: number, n: number) => new Uint32Array(b, o, n);
  const pairs = view("pairs", "f32", [[G, K, K], [P, G, K, K]], f32);
  return {
    header,
    bytes: bytes.byteLength,
    strength: view("strength", "f32", [[P, 5, K]], f32).array,
    pairs: pairs.array,
    pairsPerPatch: pairs.rank === 4,
    strengthSupport: view("strength_support", "u32", [[P, 5, K]], u32).array,
    support: view("support", "u32", [[G, K, K]], u32).array,
  };
}

/**
 * Resolves when the bundle's last 32 bytes are the SHA-256 of the rest, and rejects with a BundleError otherwise.
 * It needs crypto.subtle, which browsers give to secure contexts (https and localhost) and their Workers, and Node has.
 */
export async function verifyBundle(input: ArrayBuffer | ArrayBufferView): Promise<void> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new BundleError("checking a bundle needs crypto.subtle, which browsers give only to secure contexts");
  const bytes = bytesOf(input);
  if (bytes.length < DIGEST) throw new BundleError("not a model bundle: too short");
  const body = bytes.subarray(0, bytes.length - DIGEST);
  const plainBody = body.buffer instanceof ArrayBuffer ? new Uint8Array(body.buffer, body.byteOffset, body.byteLength) : body.slice();
  const digest = new Uint8Array(await subtle.digest("SHA-256", plainBody));
  const stored = bytes.subarray(bytes.length - DIGEST);
  if (!digest.every((b, i) => b === stored[i])) throw new BundleError("the bundle does not match its SHA-256");
}
