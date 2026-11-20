/**
 * The API returns Claude's prose between tool calls as a thinking block. Only
 * the signature marks it: block kind "narration" at protobuf fields 2 > 1 > 8.
 * pi showed these blocks as thinking, so replies to a steering message looked
 * like reasoning. The bridge now shows them as text and replays them as the
 * original signed thinking block.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { QueryContext } from "../src/query-state.js";
import { convertPiMessages, isNarration, PROVIDER_ID } from "../src/convert.js";

const { __test } = await import("../src/index.js");

// Minimal protobuf encoder, enough to build the signature envelope.
const varint = (n) => { const out = []; while (n > 127) { out.push((n % 128) | 128); n = Math.floor(n / 128); } out.push(n); return out; };
const bytesField = (field, bytes) => [...varint(field * 8 + 2), ...varint(bytes.length), ...bytes];
const varintField = (field, n) => [...varint(field * 8), ...varint(n)];
const signature = (kind) => {
	const header = [...varintField(1, 20), ...varintField(3, 2), ...varintField(7, 1), ...bytesField(8, [...Buffer.from(kind)])];
	const envelope = [...bytesField(1, header), ...bytesField(2, [1, 2, 3, 4])];
	return Buffer.from([...varintField(1, 4), ...bytesField(2, envelope)]).toString("base64");
};
const NARRATION = signature("narration");
const THINKING = signature("thinking");

describe("isNarration", () => {
	it("reads the block kind from the signature", () => {
		assert.equal(isNarration("The edge is sharp at 5 m.", NARRATION), true);
		assert.equal(isNarration("Let me check the cascades.", THINKING), false);
	});

	it("fails closed on empty text, missing or unreadable signatures", () => {
		assert.equal(isNarration("  \n", NARRATION), false);
		assert.equal(isNarration("text", undefined), false);
		assert.equal(isNarration("text", "sig"), false);
		assert.equal(isNarration("text", NARRATION.slice(0, 20)), false);
	});
});

describe("convertPiMessages", () => {
	const assistant = (provider, content) => ({ role: "assistant", provider, content });

	it("replays narration text as the signed thinking block", () => {
		const { anthropicMessages } = convertPiMessages([
			{ role: "user", content: "go" },
			assistant(PROVIDER_ID, [{ type: "text", text: "Matches your shots.\n\n", textSignature: NARRATION }]),
		]);
		assert.deepEqual(anthropicMessages[1].content, [{ type: "thinking", thinking: "Matches your shots.\n\n", signature: NARRATION }]);
	});

	it("keeps text from other providers as text", () => {
		const { anthropicMessages } = convertPiMessages([
			{ role: "user", content: "go" },
			assistant("anthropic", [{ type: "text", text: "Hi", textSignature: NARRATION }]),
		]);
		assert.deepEqual(anthropicMessages[1].content, [{ type: "text", text: "Hi" }]);
	});
});

describe("stream", () => {
	const fakeModel = { api: "anthropic-messages", provider: "anthropic", id: "test-model" };
	const toolMap = new Map([["mcp__custom-tools__bash", "bash"]]);

	function makeCtx() {
		const c = new QueryContext();
		const events = [];
		c.currentPiStream = { events, push: (e) => events.push(e), end: () => events.push({ type: "end" }) };
		c.resetTurnState(fakeModel);
		return c;
	}

	async function consume(c, messages) {
		async function* gen() { for (const m of messages) yield m; }
		await __test.consumeQuery(gen(), toolMap, fakeModel, () => false, c);
	}

	const streamEvent = (event) => ({ type: "stream_event", event });
	const thinkingBlock = (index, text, sig) => [
		streamEvent({ type: "content_block_start", index, content_block: { type: "thinking", thinking: "" } }),
		streamEvent({ type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: text } }),
		streamEvent({ type: "content_block_delta", index, delta: { type: "signature_delta", signature: sig } }),
		streamEvent({ type: "content_block_stop", index }),
	];

	it("turns a streamed narration block into text when it stops", async () => {
		const c = makeCtx();
		await consume(c, [
			streamEvent({ type: "message_start", message: { id: "msg_1" } }),
			...thinkingBlock(0, "I'll answer the question.", THINKING),
			...thinkingBlock(1, "Yes, it reproduces.", NARRATION),
			streamEvent({ type: "message_delta", delta: { stop_reason: "end_turn" } }),
			streamEvent({ type: "message_stop" }),
		]);
		assert.deepEqual(c.turnBlocks, [
			{ type: "thinking", thinking: "I'll answer the question.", thinkingSignature: THINKING },
			{ type: "text", text: "Yes, it reproduces.", textSignature: NARRATION },
		]);
		const end = c.currentPiStream.events.find((e) => e.type === "text_end");
		assert.deepEqual([end.contentIndex, end.content], [1, "Yes, it reproduces."]);
	});

	it("turns narration in a non-streamed message into text", async () => {
		const c = makeCtx();
		await consume(c, [{
			type: "assistant",
			message: { id: "msg_2", content: [
				{ type: "thinking", thinking: "Reasoning.", signature: THINKING },
				{ type: "thinking", thinking: "Reading the log.", signature: NARRATION },
			] },
		}]);
		assert.deepEqual(c.turnBlocks, [
			{ type: "thinking", thinking: "Reasoning.", thinkingSignature: THINKING },
			{ type: "text", text: "Reading the log.", textSignature: NARRATION },
		]);
	});
});
