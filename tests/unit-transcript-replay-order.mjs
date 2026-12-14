// Replay-order contract for toBridgeContext (issues #106 + terra review must-fix).
//
// The bridge's prompt-capture registry records ctx.getSystemPrompt(), which pi renders
// from the canonical section builder (preamble, tools, rules, docs, addendum,
// project_context, skills, model, cwd, then customs). The transcript replays section patches
// in Map order, where a deleted-then-re-added section (skills vanishes while `read` and
// `bash` are both disabled, then returns) or a mid-session first appearance (skills
// becomes loadable) lands at the tail instead of its canonical slot. Re-emitting in
// canonical order keeps the replayed prompt byte-identical to the recorded key, so the
// exact-match lookup never spuriously throws. A name pi does not rank — an extension's
// custom section such as `mcp_servers`, or a future pi built-in — sorts after `cwd`, where
// pi's builder puts every custom section.
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { __test } from "../src/index.js";
import { PromptCaptures, projectPromptCapture } from "../src/prompt-capture.js";

const { toBridgeContext } = __test;

function systemMessage(overrides) {
	return { role: "system", content: "", timestamp: 0, ...overrides };
}

function userMessage(text) {
	return { role: "user", content: [{ type: "text", text }], timestamp: 0 };
}

/** A transcript from pi: a content-only head carrying the initial tool set, then
 *  full-section and diff patches. `skills` is deleted then re-added, as when `read` and
 *  `bash` are disabled for a turn and later re-enabled. */
const SKILLS_REORDERED = [
	systemMessage({ content: "", toolsAdded: [{ name: "read", description: "", parameters: {} }] }),
	systemMessage({
		sections: { preamble: "P", tools: "T", rules: "R", docs: "D", cwd: "/w" },
	}),
	systemMessage({ sections: { skills: null } }),
	systemMessage({ sections: { skills: "S", cwd: "/w" } }),
	userMessage("go"),
];

/** A section pi does not rank today (say a future `environment`) present from the first
 *  patch, where the replay would put it before `cwd`. */
const UNKNOWN_SECTION_CANONICAL = [
	systemMessage({ content: "", toolsAdded: [{ name: "read", description: "", parameters: {} }] }),
	systemMessage({
		sections: { preamble: "P", tools: "T", rules: "R", docs: "D", environment: "E", cwd: "/w" },
	}),
	userMessage("go"),
];

/** The issue #153 shape: the built-ins (including `cwd`) are in the replay Map from the
 *  first patch, and a later patch introduces `mcp_servers` — the section pi's MCP extension
 *  adds once its servers connect — alongside an `addendum` that the first render did not
 *  have. Ranking unlisted names after the built-ins is what keeps `mcp_servers` from
 *  inheriting `addendum`'s rank and jumping ahead of `cwd`. */
const MCP_SECTION_LATE = [
	systemMessage({ content: "", toolsAdded: [{ name: "read", description: "", parameters: {} }] }),
	systemMessage({
		sections: {
			preamble: "P", tools: "T", rules: "R", docs: "D",
			project_context: "C", skills: "S", cwd: "/w",
		},
	}),
	systemMessage({ sections: { addendum: "A", mcp_servers: "M" } }),
	userMessage("go"),
];

function replayedSystemPrompt(messages) {
	const context = toBridgeContext({ messages, tools: undefined, systemPrompt: undefined });
	return context.systemPrompt;
}

describe("toBridgeContext section replay order", () => {
	it("accepts a fresh prompt in Pi's order even for a new built-in section", () => {
		const captures = new PromptCaptures();
		const prompt = ["P", "T", "R", "D", "E", "/w"].join("\n\n");
		captures.record(prompt, { contextFiles: [], skills: [] });
		assert.equal(toBridgeContext({ messages: UNKNOWN_SECTION_CANONICAL }, captures).systemPrompt, prompt);
	});

	it("restores model before cwd on upgrade and after a model switch", () => {
		const captures = new PromptCaptures();
		const messages = [systemMessage({ sections: { skills: "S", cwd: "/w", anvil: "<anvil>\nRules\n</anvil>" } })];
		for (const name of ["Opus", "Haiku"]) {
			const model = `<model>\n${name}\n</model>`;
			const prompt = ["S", model, "/w", "<anvil>\nRules\n</anvil>"].join("\n\n");
			captures.record(prompt, { contextFiles: [], skills: [], sections: { anvil: "Rules" } });
			messages.push(systemMessage({ sections: { model } }));
			const context = toBridgeContext({ messages }, captures);
			assert.equal(context.systemPrompt, prompt);
			assert.equal(projectPromptCapture(captures.resolveOrDerive(context.systemPrompt), { skillReadTool: "none" }),
				"<anvil>\nRules\n</anvil>");
		}
	});

	it("matches a resumed prompt when a new custom section precedes an old section in the current builder", () => {
		const sections = { anvil: "Editor rules", subagents: "Agent rules" };
		const anvil = `<anvil>\n${sections.anvil}\n</anvil>`;
		const subagents = `<subagents>\n${sections.subagents}\n</subagents>`;
		const prompt = ["P", "/w", anvil, subagents].join("\n\n");
		const captures = new PromptCaptures();
		captures.record(prompt, { contextFiles: [], skills: [], sections });
		const messages = [
			systemMessage({ sections: { preamble: "P", cwd: "/w", subagents } }),
			userMessage("old turn"),
			systemMessage({ sections: { anvil } }),
			userMessage("resume"),
		];
		const original = structuredClone(messages);
		const context = toBridgeContext({ messages }, captures);
		assert.equal(context.systemPrompt, prompt);
		assert.equal(projectPromptCapture(captures.resolveOrDerive(context.systemPrompt), { skillReadTool: "none" }),
			[anvil, subagents].join("\n\n"));
		assert.deepEqual(messages, original, "saved messages must not change");
	});

	it("re-emits sections in canonical order after a delete-then-re-add reorders the Map", () => {
		// Map replay order after the skills re-add: preamble, tools, rules, docs, cwd, skills.
		// Canonical order puts skills before cwd. Byte-equality with the canonical render is
		// what lets the prompt-capture exact-key lookup match.
		assert.equal(replayedSystemPrompt(SKILLS_REORDERED), ["P", "T", "R", "D", "S", "/w"].join("\n\n"));
	});

	it("ranks a section pi does not know about after cwd", () => {
		assert.equal(replayedSystemPrompt(UNKNOWN_SECTION_CANONICAL), ["P", "T", "R", "D", "/w", "E"].join("\n\n"));
	});

	it("puts a late-introduced custom section after cwd, matching pi's builder order", () => {
		// pi's buildSystemPrompt renders: preamble, tools, rules, docs, addendum,
		// project_context, skills, cwd, then every custom section.
		assert.equal(
			replayedSystemPrompt(MCP_SECTION_LATE),
			["P", "T", "R", "D", "A", "C", "S", "/w", "M"].join("\n\n"),
		);
	});

	it("keeps a custom section appended after the built-ins", () => {
		const messages = [
			systemMessage({ content: "", toolsAdded: [{ name: "read", description: "", parameters: {} }] }),
			systemMessage({ sections: { preamble: "P", tools: "T", cwd: "/w", myextension: "X" } }),
			userMessage("go"),
		];
		assert.equal(replayedSystemPrompt(messages), ["P", "T", "/w", "X"].join("\n\n"));
	});

	it("renders the canonical head alone unchanged (fresh-session shape)", () => {
		const messages = [
			systemMessage({
				sections: { preamble: "P", tools: "T", rules: "R", docs: "D", skills: "S", cwd: "/w" },
			}),
			userMessage("go"),
		];
		assert.equal(replayedSystemPrompt(messages), ["P", "T", "R", "D", "S", "/w"].join("\n\n"));
	});

	it("joins text-array content like string content", () => {
		const messages = [
			systemMessage({ content: [{ type: "text", text: "A" }, { type: "text", text: "B" }] }),
			systemMessage({ sections: { cwd: "/w" } }),
			userMessage("go"),
		];
		assert.equal(replayedSystemPrompt(messages), ["A\nB", "/w"].join("\n\n"));
	});

	it("reconstructs the tool set through removals and re-adds", () => {
		const grepTool = { name: "grep", description: "", parameters: {} };
		const readTool = { name: "read", description: "", parameters: {} };
		const context = toBridgeContext({
			messages: [
				systemMessage({ toolsAdded: [readTool, grepTool] }),
				systemMessage({ toolsRemoved: [{ name: "read" }] }),
				systemMessage({ toolsAdded: [readTool] }),
				userMessage("go"),
			],
			tools: undefined,
			systemPrompt: undefined,
		});
		assert.deepEqual(context.tools, [grepTool, readTool]);
	});

	it("returns a context without system messages unchanged (systemless call shape)", () => {
		const context = { messages: [userMessage("go")], systemPrompt: "P", tools: [] };
		assert.equal(toBridgeContext(context), context, "same object reference — a true no-op");
	});
});

describe("custom-section order capture checks", () => {
	const sections = { z_first: "First rule", a_second: "Second rule" };
	const first = "<z_first>\nFirst rule\n</z_first>";
	const second = "<a_second>\nSecond rule\n</a_second>";
	const prompt = ["P", "/w", first, second].join("\n\n");
	function registry() {
		const captures = new PromptCaptures();
		captures.record(prompt, { contextFiles: [], skills: [], sections });
		return captures;
	}

	it("uses recorded order, not alphabetical order, after a section is removed and restored", () => {
		const messages = [
			systemMessage({ sections: { preamble: "P", cwd: "/w", z_first: first, a_second: second } }),
			systemMessage({ sections: { z_first: null } }),
			systemMessage({ sections: { z_first: first } }),
		];
		assert.equal(toBridgeContext({ messages }, registry()).systemPrompt, prompt);
	});

	for (const [name, patch] of Object.entries({
		"changed custom text of the same length": { z_first: first.replace("First", "Other") },
		"changed built-in text of the same length": { preamble: "Q" },
		"missing section": { z_first: null },
		"extra section": { other: "Extra instructions" },
	})) {
		it(`rejects ${name}`, () => {
			const captures = registry();
			const messages = [
				systemMessage({ sections: { preamble: "P", cwd: "/w", a_second: second, z_first: first } }),
				systemMessage({ sections: patch }),
			];
			const context = toBridgeContext({ messages }, captures);
			assert.equal(context.systemPrompt, toBridgeContext({ messages }).systemPrompt);
			assert.throws(() => captures.resolveOrDerive(context.systemPrompt), /no capture/);
		});
	}

	it("keeps added content around an inherited prompt", () => {
		const captures = registry();
		const wrapped = `Child instructions\n\n${prompt}\n\nMore child instructions`;
		const context = toBridgeContext({ messages: [systemMessage({ content: wrapped })] }, captures);
		assert.equal(context.systemPrompt, wrapped);
		assert.equal(projectPromptCapture(captures.resolveOrDerive(context.systemPrompt), { skillReadTool: "none" }),
			`Child instructions\n\n${first}\n\n${second}\n\nMore child instructions`);
	});

	it("does not replace a forced prompt with a recorded prompt", () => {
		const captures = registry();
		const context = toBridgeContext({ messages: [systemMessage({ content: "Forced instructions" })] }, captures);
		assert.equal(context.systemPrompt, "Forced instructions");
		assert.throws(() => captures.resolveOrDerive(context.systemPrompt), /no capture/);
	});
});
