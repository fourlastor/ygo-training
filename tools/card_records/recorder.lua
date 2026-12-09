-- A card's script run against a stand-in for the engine that records what it declares, asks,
-- chooses and does (tools/card_records.py, its driver; docs/gen-3-candidates.md, item 11).
--
--     lua recorder.lua CARDSCRIPTS MENDED < codes > records.jsonl
--
-- CARDSCRIPTS is ProjectIgnis's repository (vendor/CardScripts of the policies), MENDED the
-- scripts the policies play in place of its own (crates/ygo-policies-duel/scripts): a script
-- is found as the engine finds it, the mended one first, then the root, official/ and
-- pre-errata/. Each line of input is a card's code; each line of output its record, in JSON.
--
-- The scripts' helpers (constant.lua, utility.lua and what it loads) run as they are. The
-- engine's own functions are stood in for: a question (Is..., Can..., Check..., a comparison
-- of a value the stand-in does not know) is a branch, each of its answers taken in a run of
-- its own, depth first; a choice is recorded with who makes it, among what and how many; an
-- action is recorded with what it is done to. Cards, groups and numbers the stand-in does not
-- know are symbols that say where they came from: the card chosen by the second choice of the
-- run, the cards of the event, the ATK of that card. A filter handed to the engine is recorded
-- as the answers that make it true: Sangan's, a monster with 1500 or less ATK that can go to
-- the hand.
--
-- What the stand-in knows, it answers as the engine would: the duel's rules (the policies'
-- MASTER_RULE_1), an effect's type, range and flags as the engine sets them, a card being
-- made by initial_effect (no status but STATUS_INITIALIZING), the effects the engine's own
-- functions put on a card (EnableReviveLimit...), and cards, groups and effects as userdata
-- to `type`. Within a run a question asked again has the answer it had, until the run does
-- something. Each run starts from the groups and effects as initial_effect left them. A run
-- is branched on for its first 40 questions, each later one taking its last answer, so a
-- loop on a count the stand-in does not know ends; runs, a card's runs and a filter's are
-- held to budgets of steps.
--
-- A card's record holds its effects as initial_effect declares them, the summoning procedures
-- it calls, what its script table lists (listed_names, listed_series...), and for each effect
-- the outcomes of its runs: the actions, choices and declared operations (SetOperationInfo) of
-- an activation, from its condition and the checks of its cost and target to its operation;
-- or, for an effect that only changes the game while it applies, the values it gives.

-- The recorder's own `type`: the scripts' one is the engine's view (below).
local type = type
local SCRIPTS, MENDED = arg[1], arg[2]
local MAX_RUNS = tonumber(os.getenv("RECORD_RUNS") or "128")
local MAX_FILTER_RUNS = tonumber(os.getenv("RECORD_FILTER_RUNS") or "64")
local MAX_DEPTH = 40 -- questions a run branches on; past them, each is answered with its last answer
local MAX_QUESTIONS = 400 -- and a run that asks more is stopped
local MAX_OUTCOMES = 48
local STEP_BUDGET = 2000 -- thousands of instructions a run may take, its filters' included
local CARD_BUDGET = tonumber(os.getenv("RECORD_CARD_BUDGET") or "200000") -- and a card's runs

local rawequal, rawget, rawset, getmetatable, setmetatable, type, select, pairs, ipairs =
	rawequal, rawget, rawset, getmetatable, setmetatable, type, select, pairs, ipairs

---------------------------------------------------------------------------------------------
-- JSON

local NULL = setmetatable({}, {__name = "null"})
local desc -- below

local function is_array(t)
	local n = 0
	for k in pairs(t) do
		if math.type(k) ~= "integer" or k < 1 then return false end
		n = n + 1
	end
	for i = 1, n do
		if rawget(t, i) == nil then return false end
	end
	return true, n
end

local ESCAPES = {['"'] = '\\"', ['\\'] = '\\\\', ['\n'] = '\\n', ['\r'] = '\\r', ['\t'] = '\\t'}

local function encode(v, out)
	local t = type(v)
	if v == nil or rawequal(v, NULL) then
		out[#out + 1] = "null"
	elseif t == "boolean" then
		out[#out + 1] = v and "true" or "false"
	elseif t == "number" then
		if math.type(v) == "integer" then
			out[#out + 1] = string.format("%d", v)
		elseif v ~= v or v == math.huge or v == -math.huge then
			out[#out + 1] = "null"
		else
			out[#out + 1] = string.format("%.17g", v)
		end
	elseif t == "string" then
		out[#out + 1] = '"' .. v:gsub('[%c"\\]', function(c)
			return ESCAPES[c] or string.format("\\u%04x", c:byte())
		end) .. '"'
	elseif t == "table" then
		if getmetatable(v) ~= nil then
			return encode(desc(v), out)
		end
		local array, n = is_array(v)
		if array then
			out[#out + 1] = "["
			for i = 1, n do
				if i > 1 then out[#out + 1] = "," end
				encode(rawget(v, i), out)
			end
			out[#out + 1] = "]"
		else
			local keys = {}
			for k in pairs(v) do keys[#keys + 1] = k end
			table.sort(keys, function(a, b) return tostring(a) < tostring(b) end)
			out[#out + 1] = "{"
			for i, k in ipairs(keys) do
				if i > 1 then out[#out + 1] = "," end
				encode(tostring(k), out)
				out[#out + 1] = ":"
				encode(rawget(v, k), out)
			end
			out[#out + 1] = "}"
		end
	else
		out[#out + 1] = '"' .. t .. '"'
	end
end

local function json(v)
	local out = {}
	encode(v, out)
	return table.concat(out)
end

---------------------------------------------------------------------------------------------
-- Runs: the branches of a function explored depth first

local Explorer = {}
Explorer.__index = Explorer

function Explorer.new()
	return setmetatable({decisions = {}, counts = {}, chosen = {}, pos = 0}, Explorer)
end

function Explorer:branch(n)
	self.pos = self.pos + 1
	local p = self.pos
	-- Past the depth the run is not branched on, and a script's loop that goes on while it is
	-- answered yes (while there are cards left, while the player wants another) is let end.
	if p > MAX_QUESTIONS then error("too many questions", 0) end
	if p > MAX_DEPTH then return n end
	local d = self.decisions[p] or 1
	if d > n then d = n end
	self.counts[p] = n
	self.chosen[p] = d
	return d
end

-- The decisions of the next run, or nil when every branch has been taken.
function Explorer:next_decisions()
	for i = #self.chosen, 1, -1 do
		if self.chosen[i] < self.counts[i] then
			local d = {}
			for j = 1, i - 1 do d[j] = self.chosen[j] end
			d[i] = self.chosen[i] + 1
			return d
		end
	end
	return nil
end

local current -- the run under way: {explorer, trace, run}
-- The groups and effects initial_effect makes, as it left them: each run starts from them
-- (a run that adds a card to a group kept alive, or sets an effect's label, leaves the next
-- run as the engine would leave a later turn, which the record does not follow).
local MADE_INITIALLY = {}
local steps, budgets = 0, {}
local card_started = 0 -- the steps when the card's record began

-- A budget past its limit raises once, in whatever runs then, and again only if a script's own
-- pcall caught it and went on for as long again: raising at each step would also raise in
-- `limited` itself, between its pcall and the budget's removal.
local uncounted = 0 -- while above 0, the stand-in's own bookkeeping runs, which is not a script's

-- `f(...)`'s value, without counting its steps against a run's budget.
local function free(f, ...)
	uncounted = uncounted + 1
	local ok, v = pcall(f, ...)
	uncounted = uncounted - 1
	if not ok then error(v, 0) end
	return v
end

debug.sethook(function()
	if uncounted > 0 then return end
	steps = steps + 1
	local budget = budgets[#budgets]
	if budget and steps > budget.limit then
		budget.limit = steps + STEP_BUDGET
		error("step limit", 2)
	end
end, "", 1000)

-- RECORD_TRACE=1 keeps the traceback of a run's error in its message.
local TRACE = os.getenv("RECORD_TRACE") == "1"

local function limited(f, ...)
	local limit = steps + STEP_BUDGET
	local depth = #budgets
	local outer = budgets[depth]
	if outer and outer.limit < limit then limit = outer.limit end
	budgets[depth + 1] = {limit = limit}
	local r
	if TRACE then
		r = table.pack(xpcall(f, debug.traceback, ...))
	else
		r = table.pack(pcall(f, ...))
	end
	for i = #budgets, depth + 1, -1 do budgets[i] = nil end
	return r
end

-- A question's key, cheaply: small lists of plain values spelled out, anything larger by its
-- identity (a symbol's description is the same table each time it is asked about).
local function key_of(v, depth)
	local t = type(v)
	if t ~= "table" then return t:sub(1, 1) .. tostring(v) end
	if depth > 3 or getmetatable(v) ~= nil or #v > 8 or next(v, #v > 0 and #v or nil) ~= nil then
		return string.format("@%p", v)
	end
	local parts = {}
	for i = 1, #v do parts[i] = key_of(v[i], depth + 1) end
	return "{" .. table.concat(parts, ",") .. "}"
end

local function note(event)
	local trace = current.trace
	trace[#trace + 1] = event
	-- What the run does may change what it would be answered next.
	if event[1] == "do" then current.answered = {} end
end

-- A question with the answers `values`, one of them taken: the run's decision. Asked again
-- before the run does anything, a question has the answer it had: a card the run found
-- related to its effect is still related, a card found to have an effect still has it.
local function ask(guard, values)
	local answered = current.answered
	local key
	if answered then
		key = free(key_of, guard, 0)
		local known = answered[key]
		if known ~= nil then return known end
	end
	local d = current.explorer:branch(#values)
	local v = values[d]
	note({"if", guard, v})
	if answered and v ~= nil then answered[key] = v end
	return v
end

local BOOL = {true, false}
local PLAYERS = {0, 1}
local LOCATIONS, POSITIONS, PHASES, DICE -- once constant.lua is in

-- Each run of `f`, as many as MAX_RUNS or every branch: {trace, ok, value or error}.
local function copy(t)
	local c = {}
	for k, v in pairs(t) do c[k] = v end
	return c
end

-- What `MADE_INITIALLY` holds now, to be put back by `restore`.
local function kept()
	local state = {}
	for i, o in ipairs(MADE_INITIALLY) do
		state[i] = {o, copy(rawget(o, "__parts") or rawget(o, "__fields"))}
	end
	return state
end

local function restore(state)
	for _, s in ipairs(state) do
		local o, saved = s[1], s[2]
		if rawget(o, "__parts") then
			rawset(o, "__parts", copy(saved))
			rawset(o, "__at", 0)
		else
			rawset(o, "__fields", copy(saved))
		end
	end
end

local function explore(f, max_runs, state)
	local saved = current
	local explorer = Explorer.new()
	local runs, decisions = {}, {}
	local complete = false
	for _ = 1, max_runs do
		if steps - card_started > CARD_BUDGET then break end
		explorer.decisions, explorer.counts, explorer.chosen, explorer.pos = decisions, {}, {}, 0
		current = {explorer = explorer, trace = {}, run = {picks = 0, made = 0, infos = {}}, answered = {}}
		if state then restore(state) end
		local r = limited(f)
		runs[#runs + 1] = {trace = current.trace, ok = r[1], value = r[2]}
		decisions = explorer:next_decisions()
		if not decisions then
			complete = true
			break
		end
	end
	current = saved
	return runs, complete
end

---------------------------------------------------------------------------------------------
-- Symbols: what the stand-in does not know, by where it came from

local Sym = {}
local Card, Duel, Effect, Group, Debug = {}, {}, {}, {}, {}
local EffectObj, GroupObj = {}, {}
local THIS -- the card whose script runs
local SCRIPT, SCRIPT_CODE -- its script table and code
local formula -- below

local function sym(kind, d)
	return setmetatable({__kind = kind, __desc = d}, Sym)
end

local function is_sym(v)
	return getmetatable(v) == Sym
end

function desc(v)
	local t = type(v)
	if v == nil then return NULL end
	if t == "number" or t == "string" or t == "boolean" then return v end
	if t == "function" then return {"fn"} end
	if t == "table" then
		local mt = getmetatable(v)
		if mt == Sym then return rawget(v, "__desc") end
		if mt == EffectObj then return {"effect", rawget(v, "__id")} end
		if mt == GroupObj then return v:__describe() end
		if rawequal(v, NULL) then return NULL end
		if mt == nil then
			local out = {}
			for k, x in pairs(v) do out[k] = desc(x) end
			return out
		end
		return {"table"}
	end
	return {t}
end

local function descs(...)
	local out = {}
	for i = 1, select("#", ...) do out[i] = desc((select(i, ...))) end
	return out
end

local function card(d) return sym("card", d) end
local function number(d) return sym("number", d) end
local function effect_sym(d) return sym("effect", d) end
local group -- below

local function op(name, a, b)
	if b == nil then return number({name, desc(a)}) end
	return number({name, desc(a), desc(b)})
end

local function is_group(v)
	return getmetatable(v) == GroupObj or (is_sym(v) and rawget(v, "__kind") == "group")
end

local function as_group(v)
	if getmetatable(v) == GroupObj then return v end
	if is_sym(v) and rawget(v, "__kind") == "group" then return group({{"group", rawget(v, "__desc")}}) end
	if v == nil then return group({}) end
	return group({{"card", v}})
end

Sym.__add = function(a, b)
	if is_group(a) or is_group(b) then return as_group(a) + as_group(b) end
	return op("+", a, b)
end
Sym.__sub = function(a, b)
	if is_group(a) or is_group(b) then return as_group(a) - as_group(b) end
	return op("-", a, b)
end
Sym.__mul = function(a, b) return op("*", a, b) end
Sym.__div = function(a, b) return op("/", a, b) end
Sym.__idiv = function(a, b) return op("//", a, b) end
Sym.__mod = function(a, b) return op("%", a, b) end
Sym.__pow = function(a, b) return op("^", a, b) end
Sym.__unm = function(a) return op("neg", a) end
Sym.__bor = function(a, b) return op("|", a, b) end
Sym.__bxor = function(a, b) return op("~", a, b) end
Sym.__shl = function(a, b) return op("<<", a, b) end
Sym.__shr = function(a, b) return op(">>", a, b) end
Sym.__bnot = function(a) return op("bnot", a) end
Sym.__concat = function(a, b) return tostring(a) .. tostring(b) end
Sym.__tostring = function() return "?" end
Sym.__len = function(a) return number({"count", desc(a)}) end
Sym.__call = function(a, ...) return sym("any", {"call", desc(a)}) end
-- A mask's bits set or not: the answer is the mask or none of it.
Sym.__band = function(a, b)
	local value, mask = a, b
	if not is_sym(a) then value, mask = b, a end
	if math.type(mask) == "integer" then
		return ask({"&", desc(value), mask}, {mask, 0})
	end
	if is_group(a) or is_group(b) then return as_group(a):__intersect(as_group(b)) end
	return op("&", a, b)
end
Sym.__lt = function(a, b) return ask({"<", desc(a), desc(b)}, BOOL) end
Sym.__le = function(a, b) return ask({"<=", desc(a), desc(b)}, BOOL) end
Sym.__eq = function(a, b) return ask({"==", desc(a), desc(b)}, BOOL) end

-- The engine's own functions, stood in for by name.
local PRIMITIVES = {card = {}, duel = {}, effect = {}, group = {}, debug = {}, any = {}}
local generic -- below

local function primitive(kind, name)
	local f = PRIMITIVES[kind][name]
	if f == nil then
		f = function(...) return generic(kind, name, ...) end
		PRIMITIVES[kind][name] = f
	end
	return f
end

-- Only the engine's own names, which are capitalized, are stood in for: a script table's own
-- fields (global_check, s[0]) are nil until the script sets them, as in the engine, where a
-- script table's lookups end in Card.
local function engine_name(k)
	return type(k) == "string" and k:match("^%u") ~= nil
end
setmetatable(Card, {__index = function(_, k) if engine_name(k) then return primitive("card", k) end end})
setmetatable(Duel, {__index = function(_, k) if engine_name(k) then return primitive("duel", k) end end})
setmetatable(Effect, {__index = function(_, k) if engine_name(k) then return primitive("effect", k) end end})
setmetatable(Group, {__index = function(_, k) if engine_name(k) then return primitive("group", k) end end})
setmetatable(Debug, {__index = function(_, k) if engine_name(k) then return primitive("debug", k) end end})
rawset(Card, "__index", Card)

local KIND_TABLES = {card = {Card}, effect = {Effect}, group = {Group}, number = {}, any = {Card, Effect, Group}}

Sym.__index = function(obj, key)
	if type(key) ~= "string" then return nil end
	local first = key:sub(1, 1)
	if first:lower() == first then
		-- A field of a card's script table (listed_names, material...): this card's own.
		if rawequal(obj, THIS) and SCRIPT then return SCRIPT[key] end
		return nil
	end
	local kind = rawget(obj, "__kind")
	for _, t in ipairs(KIND_TABLES[kind] or {}) do
		local f = rawget(t, key)
		if f ~= nil then return f end
	end
	if kind == "any" or kind == "number" then return primitive("any", key) end
	return primitive(kind, key)
end

---------------------------------------------------------------------------------------------
-- Groups: cards known one by one, and symbolic parts

local group_count = 0

function group(parts)
	group_count = group_count + 1
	local g = setmetatable({__parts = parts or {}, __at = 0, __n = group_count}, GroupObj)
	if current and current.initial then MADE_INITIALLY[#MADE_INITIALLY + 1] = g end
	return g
end

GroupObj.__index = function(g, key)
	local own = rawget(GroupObj, key)
	if own ~= nil then return own end
	return Group[key]
end

function GroupObj:__describe()
	local parts = rawget(self, "__parts")
	if #parts == 1 then
		local p = parts[1]
		if p[1] == "group" then return p[2] end
	end
	local out = {"cards"}
	for _, p in ipairs(parts) do
		out[#out + 1] = p[1] == "card" and desc(p[2]) or p[2]
	end
	return out
end

function GroupObj:__known()
	for _, p in ipairs(rawget(self, "__parts")) do
		if p[1] ~= "card" then return false end
	end
	return true
end

function GroupObj:__members()
	local out = {}
	for _, p in ipairs(rawget(self, "__parts")) do
		if p[1] == "card" then
			out[#out + 1] = p[2]
		else
			-- The cards of a part the stand-in does not know: as many as it is known to hold
			-- (a selection of at least two), else one, the same each time.
			if not p.members then
				local n = p[3] or 1
				p.members = {}
				for i = 1, n do
					p.members[i] = card(n == 1 and {"in", p[2]} or {"in", p[2], i})
				end
			end
			for _, c in ipairs(p.members) do out[#out + 1] = c end
		end
	end
	return out
end

function GroupObj:__intersect(other)
	return group({{"group", {"both", desc(self), desc(other)}}})
end

GroupObj.__add = function(a, b)
	local parts = {}
	for _, p in ipairs(rawget(as_group(a), "__parts")) do parts[#parts + 1] = p end
	for _, p in ipairs(rawget(as_group(b), "__parts")) do parts[#parts + 1] = p end
	return group(parts)
end
GroupObj.__sub = function(a, b)
	return group({{"group", {"minus", desc(a), desc(b)}}})
end
GroupObj.__band = function(a, b) return as_group(a):__intersect(as_group(b)) end
GroupObj.__len = function(g)
	if g:__known() then return #rawget(g, "__parts") end
	return number({"count", desc(g)})
end
GroupObj.__eq = function(a, b) return ask({"==", desc(a), desc(b)}, BOOL) end
GroupObj.__lt = function(a, b) return ask({"<", desc(a), desc(b)}, BOOL) end
GroupObj.__le = function(a, b) return ask({"<=", desc(a), desc(b)}, BOOL) end
GroupObj.__tostring = function() return "group" end

---------------------------------------------------------------------------------------------
-- Effects: objects whose fields are kept

local effect_count = 0
local REGISTERED -- the effects of the card being recorded, as initial_effect leaves them
local PROCEDURES -- the summoning procedures it calls
local PROCEDURE_STACK = {}

local function new_effect(owner)
	effect_count = effect_count + 1
	local e = setmetatable({__id = effect_count, __fields = {owner = owner, handler = owner}}, EffectObj)
	if #PROCEDURE_STACK > 0 then rawget(e, "__fields").procedure = PROCEDURE_STACK[1] end
	if current and current.initial then MADE_INITIALLY[#MADE_INITIALLY + 1] = e end
	return e
end

EffectObj.__index = function(e, key)
	return Effect[key]
end
EffectObj.__tostring = function() return "effect" end
EffectObj.__eq = function(a, b) return ask({"==", desc(a), desc(b)}, BOOL) end

local function fields(e)
	return rawget(e, "__fields")
end

local ACTIVATED -- the types of effects a player activates, once constant.lua is in

-- What an effect declares, as written in its record.
local function declaration(e)
	local f = fields(e)
	local out = {id = rawget(e, "__id")}
	for _, k in ipairs({"Description", "Category", "Type", "Code", "Property", "Property2", "Range", "OwnerPlayer"}) do
		if f[k] ~= nil then out[k:lower()] = desc(f[k]) end
	end
	if f.TargetRange then out.target_range = descs(table.unpack(f.TargetRange, 1, 2)) end
	if f.AbsoluteRange then out.absolute_range = descs(table.unpack(f.AbsoluteRange, 1, 3)) end
	if f.CountLimit then out.count_limit = descs(table.unpack(f.CountLimit, 1, 3)) end
	if f.HintTiming then out.hint_timing = descs(table.unpack(f.HintTiming, 1, 2)) end
	if f.Reset then out.reset = descs(table.unpack(f.Reset, 1, 2)) end
	if f.Label then out.label = descs(table.unpack(f.Label, 1, f.Label.n)) end
	if f.LabelObject ~= nil then out.label_object = desc(f.LabelObject) end
	local functions = {}
	for _, k in ipairs({"Condition", "Cost", "Target", "Operation", "Value"}) do
		if type(f[k]) == "function" then functions[#functions + 1] = k:lower() end
	end
	if #functions > 0 then out.functions = functions end
	if f.Value ~= nil and type(f.Value) ~= "function" then out.value = desc(f.Value) end
	if f.procedure then out.procedure = f.procedure end
	if f.engine then out.engine = true end
	if f.registered then out.registered = f.registered end
	return out
end

local SETTERS = {
	SetDescription = "Description", SetCategory = "Category", SetCode = "Code", SetRange = "Range", SetCondition = "Condition", SetCost = "Cost",
	SetTarget = "Target", SetOperation = "Operation", SetValue = "Value", SetOwnerPlayer = "OwnerPlayer",
	SetLabelObject = "LabelObject",
}
for name, field in pairs(SETTERS) do
	rawset(Effect, name, function(e, v)
		if getmetatable(e) ~= EffectObj then return end
		fields(e)[field] = v
	end)
end
local NUMBERS = {Description = 1, Category = 1, Type = 1, Code = 1, Property = 1, Range = 1}
for _, field in ipairs({"Description", "Category", "Type", "Code", "Range", "Condition",
	"Cost", "Target", "Operation", "Value", "LabelObject"}) do
	rawset(Effect, "Get" .. field, function(e)
		if getmetatable(e) ~= EffectObj then
			if field == "LabelObject" then return sym("any", {"label object", desc(e)}) end
			if NUMBERS[field] then return number({"Get" .. field, desc(e)}) end
			return sym("any", {"Get" .. field, desc(e)})
		end
		local v = fields(e)[field]
		if v == nil and NUMBERS[field] then return 0 end
		return v
	end)
end
local function keep(name, field, n)
	rawset(Effect, name, function(e, ...)
		if getmetatable(e) ~= EffectObj then return end
		fields(e)[field] = table.pack(...)
		if n then fields(e)[field].n = math.max(fields(e)[field].n, n) end
	end)
end
keep("SetTargetRange", "TargetRange", 2)
keep("SetAbsoluteRange", "AbsoluteRange", 3)
keep("SetCountLimit", "CountLimit", 3)
keep("SetHintTiming", "HintTiming", 2)
keep("SetReset", "Reset", 2)
keep("SetLabel", "Label")

-- As the engine sets them (libeffect.cpp): an activated effect's type is also of the actions,
-- an activation, ignition or quick effect a field effect, an activation's range the Spell &
-- Trap Zones, Field Zone and hand, a Flip effect a trigger of the flip; the low bits of the
-- flags (0x4f) are the engine's own.
rawset(Effect, "SetType", function(e, v)
	if getmetatable(e) ~= EffectObj then return end
	local f = fields(e)
	if math.type(v) ~= "integer" then
		f.Type = v
		return
	end
	if v & 0x0ff0 ~= 0 then v = v | EFFECT_TYPE_ACTIONS else v = v & ~EFFECT_TYPE_ACTIONS end
	if v & (EFFECT_TYPE_ACTIVATE | EFFECT_TYPE_IGNITION | EFFECT_TYPE_QUICK_O | EFFECT_TYPE_QUICK_F) ~= 0 then
		v = v | EFFECT_TYPE_FIELD
	end
	if v & EFFECT_TYPE_ACTIVATE ~= 0 then f.Range = LOCATION_SZONE + LOCATION_FZONE + LOCATION_HAND end
	if v & EFFECT_TYPE_FLIP ~= 0 then
		f.Code = EVENT_FLIP
		if v & EFFECT_TYPE_TRIGGER_O == 0 then v = v | EFFECT_TYPE_TRIGGER_F end
	end
	f.Type = v
end)
rawset(Effect, "SetProperty", function(e, flags, flags2)
	if getmetatable(e) ~= EffectObj then return end
	if math.type(flags) == "integer" then flags = flags & ~0x4f end
	fields(e).Property, fields(e).Property2 = flags, flags2
end)
rawset(Effect, "GetProperty", function(e)
	if getmetatable(e) ~= EffectObj then return number({"GetProperty", desc(e)}), number({"GetProperty2", desc(e)}) end
	return fields(e).Property or 0, fields(e).Property2 or 0
end)
rawset(Effect, "CreateEffect", function(c) return new_effect(c) end)
rawset(Effect, "GlobalEffect", function() return new_effect(nil) end)
rawset(Effect, "Clone", function(e)
	if getmetatable(e) ~= EffectObj then return effect_sym({"clone", desc(e)}) end
	local copy = new_effect(fields(e).owner)
	local f = fields(copy)
	for k, v in pairs(fields(e)) do
		if k ~= "registered" then f[k] = v end
	end
	f.clone_of = rawget(e, "__id")
	return copy
end)
rawset(Effect, "GetLabel", function(e)
	if getmetatable(e) ~= EffectObj then return number({"label", desc(e)}) end
	local l = fields(e).Label
	if not l then return 0 end
	return table.unpack(l, 1, math.max(l.n, 1))
end)
rawset(Effect, "GetTargetRange", function(e)
	if getmetatable(e) ~= EffectObj then return number({"range", desc(e)}), number({"range", desc(e)}) end
	local r = fields(e).TargetRange
	if not r then return 0, 0 end
	return r[1], r[2]
end)
rawset(Effect, "GetCountLimit", function(e)
	if getmetatable(e) ~= EffectObj then return number({"count limit", desc(e)}) end
	local r = fields(e).CountLimit
	if not r then return 0 end
	return r[1], r[2], r[3]
end)
rawset(Effect, "GetHandler", function(e)
	if getmetatable(e) ~= EffectObj then return card({"handler", desc(e)}) end
	return fields(e).handler or card({"handler", desc(e)})
end)
rawset(Effect, "GetOwner", function(e)
	if getmetatable(e) ~= EffectObj then return card({"owner", desc(e)}) end
	return fields(e).owner or card({"owner", desc(e)})
end)
rawset(Effect, "GetHandlerPlayer", function(e)
	if getmetatable(e) ~= EffectObj then return ask({"GetHandlerPlayer", desc(e)}, PLAYERS) end
	return 0
end)
rawset(Effect, "GetOwnerPlayer", function(e)
	if getmetatable(e) ~= EffectObj then return ask({"GetOwnerPlayer", desc(e)}, PLAYERS) end
	return fields(e).OwnerPlayer or 0
end)
rawset(Effect, "GetFieldID", function(e)
	if getmetatable(e) ~= EffectObj then return number({"field id", desc(e)}) end
	return rawget(e, "__id")
end)
local function has(field)
	return function(e, bits)
		if getmetatable(e) ~= EffectObj then
			return ask({"Is" .. field, desc(e), desc(bits)}, BOOL)
		end
		local v = fields(e)[field] or 0
		if is_sym(v) or is_sym(bits) then return ask({"Is" .. field, desc(e), desc(bits)}, BOOL) end
		return (v & bits) ~= 0
	end
end
rawset(Effect, "IsHasType", has("Type"))
rawset(Effect, "IsHasCategory", has("Category"))
rawset(Effect, "IsHasProperty", has("Property"))
rawset(Effect, "IsActivated", function(e)
	if getmetatable(e) ~= EffectObj then return ask({"IsActivated", desc(e)}, BOOL) end
	return ((fields(e).Type or 0) & ACTIVATED) ~= 0
end)
rawset(Effect, "IsDeleted", function() return false end)
rawset(Effect, "Reset", function(e) note({"do", "Reset", desc(e)}) end)

---------------------------------------------------------------------------------------------
-- What a run is: its targets, the choices it made

local function run()
	return current.run
end

local function pick(kind, chooser, ...)
	local r = run()
	r.picks = r.picks + 1
	note({"pick", kind, desc(chooser), r.picks, ...})
	return r.picks
end

-- The cards picked by the `k`th choice of a run, from `from`: at least `min` of them, where the
-- script asks for at least two.
local function picked(k, from, min)
	local n = math.type(min) == "integer" and min >= 2 and math.min(min, 5) or nil
	return group({{"group", {"picked", k, from}, n}})
end

local CARD_RESULTS = {
	GetEquipTarget = true, GetReasonCard = true, GetBattleTarget = true, GetFirstCardTarget = true,
	GetPreviousEquipTarget = true, GetOverlayTarget = true, GetCardTarget = false,
}
local MAYBE_CARDS = {
	GetEquipTarget = true, GetBattleTarget = true, GetFirstCardTarget = true, GetPreviousEquipTarget = true,
	GetOverlayTarget = true, GetReasonCard = true, GetAttackTarget = true, GetFirstMatchingCard = true,
	GetFieldCard = true,
}
local EFFECT_RESULTS = {GetReasonEffect = true, GetActivateEffect = true, IsHasEffect = false}
local PLAYER_RESULTS = {
	GetControler = true, GetOwner = true, GetPreviousControler = true, GetSummonPlayer = true,
	GetReasonPlayer = true, GetTurnPlayer = true, GetOwnerPlayer = true, GetHandlerPlayer = true,
}
local LOCATION_RESULTS = {GetLocation = true, GetPreviousLocation = true, GetDestination = true,
	GetSummonLocation = true, GetActivateLocation = true}
local POSITION_RESULTS = {GetPosition = true, GetPreviousPosition = true, GetBattlePosition = true}
local FLAG_RESULTS = {GetFlagEffect = true, GetCustomActivityCount = true, GetActivityCount = true}

-- A function of the engine not stood in for one by one, by its name.
function generic(kind, name, ...)
	local subject, rest
	if kind == "duel" or kind == "debug" then
		subject, rest = nil, descs(...)
	else
		subject = ...
		rest = descs(select(2, ...))
	end
	local guard = {name}
	if subject ~= nil then guard[2] = desc(subject) end
	for _, a in ipairs(rest) do guard[#guard + 1] = a end
	if kind == "debug" then return nil end
	if name:match("^Is") or name:match("^Can") or name:match("^Check") or name:match("^Has") then
		return ask(guard, BOOL)
	end
	if PLAYER_RESULTS[name] then return ask(guard, PLAYERS) end
	if LOCATION_RESULTS[name] then return ask(guard, LOCATIONS) end
	if POSITION_RESULTS[name] then return ask(guard, POSITIONS) end
	if FLAG_RESULTS[name] then return ask(guard, {0, 1}) end
	if MAYBE_CARDS[name] then
		if not ask({"exists", guard}, BOOL) then return nil end
		return card(guard)
	end
	if CARD_RESULTS[name] then return card(guard) end
	if EFFECT_RESULTS[name] then return effect_sym(guard) end
	if name:match("Group$") or name:match("Material$") then return group({{"group", guard}}) end
	if name:match("^Get") then return sym(kind == "any" and "any" or "number", guard) end
	if name:match("^Select") then
		local k = pick(name, table.unpack(guard, 2))
		return picked(k)
	end
	if name:match("^Announce") then
		pick(name, table.unpack(guard, 2))
		return number({"announced", name})
	end
	note({"do", name, table.unpack(guard, 2)})
	return number({"done", name})
end

---------------------------------------------------------------------------------------------
-- Cards

rawset(Card, "RegisterEffect", function(c, e, forced)
	if getmetatable(e) ~= EffectObj then return 0 end
	local f = fields(e)
	f.handler = c
	if REGISTERED and rawequal(c, THIS) and current.initial then
		f.registered = "card"
		REGISTERED[#REGISTERED + 1] = e
	else
		f.registered = {"card", desc(c)}
		note({"effect", "on card", desc(c), declaration(e)})
	end
	return rawget(e, "__id")
end)
-- The engine's own functions that put an effect on a card, as libcard.cpp does: straight onto
-- the card, past the scripts' wrappers of Card.RegisterEffect.
local register_on_card = Card.RegisterEffect
local function engine_effect(c, code, flags, value)
	local e = new_effect(c)
	local f = fields(e)
	f.Type, f.Code, f.Property, f.Value, f.engine = EFFECT_TYPE_SINGLE, code, flags, value, true
	register_on_card(c, e)
end
local function engine_function(name, effects)
	rawset(Card, name, function(c, ...)
		note({"do", name, desc(c), table.unpack(descs(...))})
		effects(c, ...)
	end)
end
engine_function("EnableUnsummonable", function(c)
	engine_effect(c, EFFECT_UNSUMMONABLE_CARD, EFFECT_FLAG_CANNOT_DISABLE | EFFECT_FLAG_UNCOPYABLE)
end)
engine_function("EnableReviveLimit", function(c)
	engine_effect(c, EFFECT_UNSUMMONABLE_CARD, EFFECT_FLAG_CANNOT_DISABLE | EFFECT_FLAG_UNCOPYABLE)
	engine_effect(c, EFFECT_REVIVE_LIMIT, EFFECT_FLAG_CANNOT_DISABLE | EFFECT_FLAG_UNCOPYABLE)
end)
engine_function("EnableCounterPermit", function(c, counter, range)
	if math.type(counter) ~= "integer" then return end
	engine_effect(c, EFFECT_COUNTER_PERMIT | counter, 0, range or number({"counter range", desc(c)}))
end)
engine_function("SetCounterLimit", function(c, counter, limit)
	if math.type(counter) ~= "integer" then return end
	engine_effect(c, EFFECT_COUNTER_LIMIT | counter, 0, limit)
end)
engine_function("SetUniqueOnField", function(c)
	engine_effect(c, EFFECT_UNIQUE_CHECK, EFFECT_FLAG_COPY_INHERIT)
end)
rawset(Card, "IsRelateToEffect", function(c, e)
	return ask({"IsRelateToEffect", desc(c)}, BOOL)
end)
-- While initial_effect runs, the card is being made (interpreter.cpp, its STATUS_INITIALIZING)
-- and has no other status: it is not copying another's effects, for one.
rawset(Card, "IsStatus", function(c, status)
	if rawequal(c, THIS) and current.initial and math.type(status) == "integer" then
		return status & ~STATUS_INITIALIZING == 0
	end
	return ask({"IsStatus", desc(c), desc(status)}, BOOL)
end)
rawset(Card, "GetCode", function(c)
	if rawequal(c, THIS) then return SCRIPT_CODE end
	return number({"code", desc(c)})
end)
rawset(Card, "GetOriginalCode", function(c)
	if rawequal(c, THIS) then return SCRIPT_CODE end
	return number({"original code", desc(c)})
end)
rawset(Card, "GetMetatable", function(c)
	if rawequal(c, THIS) then return SCRIPT end
	return {}
end)
rawset(Card, "GetCardEffect", function(c, code) return effect_sym({"GetCardEffect", desc(c), desc(code)}) end)
rawset(Card, "GetOverlayGroup", function(c) return group({{"group", {"overlay", desc(c)}}}) end)
rawset(Card, "GetEquipGroup", function(c) return group({{"group", {"equipped", desc(c)}}}) end)
rawset(Card, "GetMaterial", function(c) return group({{"group", {"material", desc(c)}}}) end)
rawset(Card, "GetCardTarget", function(c) return group({{"group", {"card targets", desc(c)}}}) end)
rawset(Card, "IsHasEffect", function(c, code, ...)
	if ask({"IsHasEffect", desc(c), desc(code)}, BOOL) then
		return effect_sym({"has effect", desc(c), desc(code)})
	end
	return nil
end)

---------------------------------------------------------------------------------------------
-- Groups' functions

rawset(Group, "CreateGroup", function() return group({}) end)
rawset(Group, "FromCards", function(...)
	local parts = {}
	for i = 1, select("#", ...) do
		local c = select(i, ...)
		if c ~= nil then parts[#parts + 1] = {"card", c} end
	end
	return group(parts)
end)
rawset(Group, "GetFirst", function(g)
	g = as_group(g)
	local members = g:__members()
	rawset(g, "__at", 1)
	rawset(g, "__iter", members)
	return members[1]
end)
rawset(Group, "GetNext", function(g)
	g = as_group(g)
	local members = rawget(g, "__iter")
	if not members then return nil end
	local at = rawget(g, "__at") + 1
	rawset(g, "__at", at)
	return members[at]
end)
rawset(Group, "TakeatPos", function(g, i) return card({"in", desc(g), desc(i)}) end)
rawset(Group, "GetCount", function(g) return #as_group(g) end)
rawset(Group, "AddCard", function(g, ...)
	if getmetatable(g) ~= GroupObj then return g end
	for i = 1, select("#", ...) do
		local c = select(i, ...)
		if c ~= nil then
			if is_group(c) then
				for _, p in ipairs(rawget(as_group(c), "__parts")) do table.insert(rawget(g, "__parts"), p) end
			else
				table.insert(rawget(g, "__parts"), {"card", c})
			end
		end
	end
	return g
end)
rawset(Group, "Merge", Group.AddCard)
rawset(Group, "RemoveCard", function(g, c)
	if getmetatable(g) ~= GroupObj then return g end
	local parts = rawget(g, "__parts")
	for i = #parts, 1, -1 do
		if parts[i][1] == "card" and rawequal(parts[i][2], c) then table.remove(parts, i) end
	end
	return g
end)
rawset(Group, "Sub", function(g, other)
	if getmetatable(g) ~= GroupObj then return g end
	rawset(g, "__parts", {{"group", {"minus", desc(g), desc(other)}}})
	return g
end)
rawset(Group, "Remove", function(g, f, ex, ...)
	if getmetatable(g) ~= GroupObj then return g end
	rawset(g, "__parts", {{"group", {"minus", desc(g), {"filter", formula(f, ...)}}}})
	return g
end)
rawset(Group, "Clear", function(g)
	if getmetatable(g) == GroupObj then rawset(g, "__parts", {}) end
	return g
end)
rawset(Group, "Clone", function(g)
	g = as_group(g)
	local parts = {}
	for i, p in ipairs(rawget(g, "__parts")) do parts[i] = p end
	return group(parts)
end)
rawset(Group, "KeepAlive", function(g) return g end)
rawset(Group, "DeleteGroup", function() end)
rawset(Group, "IsDeleted", function() return false end)
rawset(Group, "IsContains", function(g, c) return ask({"IsContains", desc(g), desc(c)}, BOOL) end)
rawset(Group, "Includes", function(g, o) return ask({"Includes", desc(g), desc(o)}, BOOL) end)
rawset(Group, "Equal", function(g, o) return ask({"Equal", desc(g), desc(o)}, BOOL) end)

-- A group's cards that pass a filter: one by one where the group's cards are known.
rawset(Group, "Filter", function(g, f, ex, ...)
	g = as_group(g)
	if g:__known() then
		local parts = {}
		for _, p in ipairs(rawget(g, "__parts")) do
			if not rawequal(p[2], ex) and (f == nil or f(p[2], ...)) then parts[#parts + 1] = p end
		end
		return group(parts)
	end
	return group({{"group", {"filter", desc(g), formula(f, ...), desc(ex)}}})
end)
rawset(Group, "FilterCount", function(g, f, ex, ...)
	return #Group.Filter(g, f, ex, ...)
end)
rawset(Group, "IsExists", function(g, f, n, ex, ...)
	g = as_group(g)
	if g:__known() then
		local count = 0
		for _, p in ipairs(rawget(g, "__parts")) do
			if not rawequal(p[2], ex) and (f == nil or f(p[2], ...)) then count = count + 1 end
		end
		return count >= (n or 1)
	end
	return ask({"exists", desc(g), formula(f, ...), desc(n)}, BOOL)
end)
rawset(Group, "SearchCard", function(g, f, ...)
	if not ask({"exists", desc(g), formula(f, ...)}, BOOL) then return nil end
	return card({"in", {"filter", desc(g), formula(f, ...)}})
end)
rawset(Group, "GetFirstMatchingCard", Group.SearchCard)
rawset(Group, "Select", function(g, p, min, max, ex)
	local k = pick("Select", p, desc(g), desc(min), desc(max))
	return picked(k, desc(g), min)
end)
rawset(Group, "FilterSelect", function(g, p, f, min, max, ex, ...)
	local from = {"filter", desc(g), formula(f, ...)}
	local k = pick("Select", p, from, desc(min), desc(max))
	return picked(k, from, min)
end)
rawset(Group, "RandomSelect", function(g, p, n)
	local k = pick("RandomSelect", p, desc(g), desc(n))
	return picked(k, desc(g), n)
end)
rawset(Group, "SelectUnselect", function(g, sg, p, finish, cancel, min, max)
	local k = pick("SelectUnselect", p, desc(g), desc(min), desc(max))
	if not ask({"chose a card", k}, BOOL) then return nil end
	return card({"in", {"picked", k, desc(g)}})
end)
rawset(Group, "SelectWithSumEqual", function(g, p, f, sum, min, max, ...)
	local k = pick("SelectWithSum", p, desc(g), {"sum", formula(f, ...), desc(sum)}, desc(min), desc(max))
	return picked(k, desc(g), min)
end)
rawset(Group, "SelectWithSumGreater", function(g, p, f, sum, ...)
	local k = pick("SelectWithSum", p, desc(g), {"sum at least", formula(f, ...), desc(sum)})
	return picked(k, desc(g))
end)
rawset(Group, "CheckWithSumEqual", function(g, f, sum, min, max, ...)
	return ask({"sum", desc(g), formula(f, ...), desc(sum), desc(min), desc(max)}, BOOL)
end)
rawset(Group, "CheckWithSumGreater", function(g, f, sum, ...)
	return ask({"sum at least", desc(g), formula(f, ...), desc(sum)}, BOOL)
end)
rawset(Group, "GetSum", function(g, f, ...) return number({"sum", desc(g), formula(f, ...)}) end)
rawset(Group, "GetClassCount", function(g, f, ...) return number({"classes", desc(g), formula(f, ...)}) end)
rawset(Group, "GetMaxGroup", function(g, f, ...)
	return group({{"group", {"max", desc(g), formula(f, ...)}}}), number({"max", desc(g)})
end)
rawset(Group, "GetMinGroup", function(g, f, ...)
	return group({{"group", {"min", desc(g), formula(f, ...)}}}), number({"min", desc(g)})
end)
rawset(Group, "Split", function(g, f, ex, ...)
	local by = formula(f, ...)
	return group({{"group", {"filter", desc(g), by}}}), group({{"group", {"filter out", desc(g), by}}})
end)

---------------------------------------------------------------------------------------------
-- The duel's functions

local SEARCH -- folders a script is looked for in, in the engine's order
local LOADED = {}

local function find_script(name)
	for _, dir in ipairs(SEARCH) do
		local path = dir .. "/" .. name
		local f = io.open(path, "r")
		if f then
			f:close()
			return path
		end
	end
	return nil
end

rawset(Duel, "LoadScript", function(name)
	if LOADED[name] then return true end
	local path = find_script(name)
	if not path then return false end
	LOADED[name] = true
	local chunk, err = loadfile(path)
	if not chunk then error(err) end
	chunk()
	return true
end)

-- A filter's group: the cards of zones `s` (the player's own) and `o` (the opponent's).
local function zones(f, p, s, o, ex, ...)
	return {"zones", desc(p), desc(s), desc(o), formula(f, ...), desc(ex)}
end

rawset(Duel, "GetMatchingGroup", function(f, p, s, o, ex, ...)
	return group({{"group", zones(f, p, s, o, ex, ...)}})
end)
rawset(Duel, "GetMatchingGroupCount", function(f, p, s, o, ex, ...)
	return number({"count", zones(f, p, s, o, ex, ...)})
end)
rawset(Duel, "GetFirstMatchingCard", function(f, p, s, o, ex, ...)
	local from = zones(f, p, s, o, ex, ...)
	if not ask({"exists", from}, BOOL) then return nil end
	return card({"in", from})
end)
rawset(Duel, "IsExistingMatchingCard", function(f, p, s, o, n, ex, ...)
	return ask({"exists", zones(f, p, s, o, ex, ...), desc(n)}, BOOL)
end)
rawset(Duel, "IsExistingTarget", function(f, p, s, o, n, ex, ...)
	return ask({"exists target", zones(f, p, s, o, ex, ...), desc(n)}, BOOL)
end)
rawset(Duel, "GetFieldGroup", function(p, s, o)
	return group({{"group", {"zones", desc(p), desc(s), desc(o)}}})
end)
rawset(Duel, "GetFieldGroupCount", function(p, s, o)
	return number({"count", {"zones", desc(p), desc(s), desc(o)}})
end)
rawset(Duel, "GetDecktopGroup", function(p, n)
	return group({{"group", {"deck top", desc(p), desc(n)}}})
end)
rawset(Duel, "GetDeckbottomGroup", function(p, n)
	return group({{"group", {"deck bottom", desc(p), desc(n)}}})
end)
rawset(Duel, "SelectMatchingCard", function(sp, f, p, s, o, min, max, ex, ...)
	local from = zones(f, p, s, o, ex, ...)
	local k = pick("Select", sp, from, desc(min), desc(max))
	return picked(k, from, min)
end)
rawset(Duel, "SelectTarget", function(sp, f, p, s, o, min, max, ex, ...)
	local from = zones(f, p, s, o, ex, ...)
	local k = pick("Target", sp, from, desc(min), desc(max))
	local g = picked(k, from, min)
	local r = run()
	r.targets = r.targets and (r.targets + g) or g
	return g
end)
rawset(Duel, "SetTargetCard", function(g)
	local r = run()
	r.targets = r.targets and (r.targets + as_group(g)) or as_group(g)
	note({"do", "SetTargetCard", desc(g)})
end)
rawset(Duel, "GetFirstTarget", function()
	local targets = run().targets
	if targets then
		local members = targets:__members()
		return table.unpack(members)
	end
	return card({"target"})
end)
rawset(Duel, "GetTargetCards", function()
	return run().targets or group({{"group", {"targets"}}})
end)
rawset(Duel, "GetTargetGroup", Duel.GetTargetCards)
rawset(Duel, "SetTargetPlayer", function(p)
	run().target_player = p
	note({"do", "SetTargetPlayer", desc(p)})
end)
rawset(Duel, "SetTargetParam", function(v)
	run().target_param = v
	note({"do", "SetTargetParam", desc(v)})
end)
rawset(Duel, "SetOperationInfo", function(ch, cat, g, n, p, param)
	note({"info", desc(cat), desc(g), desc(n), desc(p), desc(param)})
	local r = run()
	if r.infos and math.type(cat) == "integer" then r.infos[cat] = {g, n, p, param} end
end)
rawset(Duel, "SetPossibleOperationInfo", function(ch, cat, g, n, p, param)
	note({"maybe info", desc(cat), desc(g), desc(n), desc(p), desc(param)})
end)
rawset(Duel, "GetOperationInfo", function(ch, cat)
	local r = run()
	if ch == 0 and r.infos and r.infos[cat] and r.phase ~= "check" then
		local info = r.infos[cat]
		return true, info[1], info[2], info[3], info[4]
	end
	if not ask({"operation info", desc(ch), desc(cat)}, BOOL) then return false end
	return true, group({{"group", {"info", desc(ch), desc(cat)}}}), number({"info count", desc(ch), desc(cat)}),
		ask({"info player", desc(ch), desc(cat)}, PLAYERS), number({"info param", desc(ch), desc(cat)})
end)
rawset(Duel, "GetPossibleOperationInfo", Duel.GetOperationInfo)
rawset(Duel, "GetChainInfo", function(ch, ...)
	local own = ch == 0 and current.run
	local out = {}
	local n = select("#", ...)
	for i = 1, n do
		local info = select(i, ...)
		local v
		if info == CHAININFO_TARGET_CARDS then
			v = own and own.targets or group({{"group", {"chain targets", desc(ch)}}})
		elseif info == CHAININFO_TARGET_PLAYER then
			v = own and own.target_player
			if v == nil then v = ask({"chain target player", desc(ch)}, PLAYERS) end
		elseif info == CHAININFO_TARGET_PARAM then
			v = own and own.target_param
			if v == nil then v = number({"chain target param", desc(ch)}) end
		elseif info == CHAININFO_TRIGGERING_EFFECT or info == CHAININFO_DISABLE_REASON then
			v = effect_sym({"chain effect", desc(ch)})
		elseif info == CHAININFO_TRIGGERING_PLAYER or info == CHAININFO_TRIGGERING_CONTROLER
			or info == CHAININFO_DISABLE_PLAYER then
			v = ask({"chain player", desc(ch), info}, PLAYERS)
		elseif info == CHAININFO_TRIGGERING_LOCATION then
			v = ask({"chain location", desc(ch)}, LOCATIONS)
		elseif info == CHAININFO_TRIGGERING_SETCODES then
			v = {number({"chain setcode", desc(ch)})}
		else
			v = sym("any", {"chain info", desc(ch), info})
		end
		out[i] = v
	end
	return table.unpack(out, 1, n)
end)
-- The duel's rules, as the policies' duels have them (DuelOptions::MASTER_RULE_1).
local DUEL_FLAGS = tonumber(os.getenv("RECORD_DUEL_FLAGS") or "0xD0700")
rawset(Duel, "IsDuelType", function(flag)
	if math.type(flag) ~= "integer" then return ask({"IsDuelType", desc(flag)}, BOOL) end
	return (DUEL_FLAGS & flag) == flag
end)
rawset(Duel, "GetDuelType", function() return DUEL_FLAGS end)
rawset(Duel, "GetTurnPlayer", function() return ask({"turn player"}, PLAYERS) end)
-- The chain: the run's effect resolves alone in it, or is checked or activated at a chain of
-- one link or none.
rawset(Duel, "IsChainSolving", function() return run().phase == "resolve" end)
rawset(Duel, "GetCurrentChain", function()
	local r = run()
	if r.phase == "resolve" or r.phase == "activate" then return 1 end
	return ask({"chain links"}, {0, 1})
end)
rawset(Duel, "GetReasonEffect", function()
	local r = run()
	if r.effect and r.phase ~= "check" then return r.effect end
	return effect_sym({"reason effect"})
end)
rawset(Duel, "GetCurrentPhase", function() return ask({"phase"}, PHASES) end)
rawset(Duel, "GetAttacker", function() return card({"attacker"}) end)
rawset(Duel, "GetAttackTarget", function()
	if not ask({"attack target exists"}, BOOL) then return nil end
	return card({"attack target"})
end)
rawset(Duel, "GetBattleMonster", function(p)
	return card({"battling", desc(p)}), card({"battling against", desc(p)})
end)
rawset(Duel, "GetOperatedGroup", function()
	return group({{"group", {"operated", run().made}}})
end)
rawset(Duel, "GetLocationCount", function(p, loc, ...)
	return number({"free zones", desc(p), desc(loc)})
end)
rawset(Duel, "CreateToken", function(p, code)
	note({"do", "CreateToken", desc(p), desc(code)})
	return card({"token", desc(code)})
end)
rawset(Duel, "SelectOption", function(p, ...)
	local n = select("#", ...)
	local options = {}
	for i = 1, n do options[i] = i - 1 end
	local choice = ask({"option", n}, options)
	pick("Option", p, choice, n)
	return choice
end)
rawset(Duel, "SelectEffect", function(p, ...)
	local n = select("#", ...)
	local options = {}
	for i = 1, n do
		local o = select(i, ...)
		if type(o) == "table" and o[1] ~= false then options[#options + 1] = i end
	end
	if #options == 0 then return nil end
	local choice = ask({"effect option", n}, options)
	pick("Option", p, choice, n)
	return choice
end)
rawset(Duel, "SelectYesNo", function(p, d)
	local yes = ask({"yes or no", desc(d)}, BOOL)
	pick("YesNo", p, yes)
	return yes
end)
rawset(Duel, "SelectEffectYesNo", function(p, c, d)
	local yes = ask({"yes or no", desc(d)}, BOOL)
	pick("YesNo", p, yes)
	return yes
end)
rawset(Duel, "SelectPosition", function(p, c, mask)
	local options = {}
	if math.type(mask) == "integer" then
		for _, pos in ipairs(POSITIONS) do
			if mask & pos ~= 0 then options[#options + 1] = pos end
		end
	end
	if #options == 0 then options = {POSITIONS[1]} end
	local pos = ask({"position"}, options)
	pick("Position", p, pos)
	return pos
end)
rawset(Duel, "TossCoin", function(p, n)
	n = math.type(n) == "integer" and n or 1
	local out = {}
	local r = run()
	for i = 1, math.min(n, 3) do
		r.tosses = (r.tosses or 0) + 1
		out[i] = ask({"coin", r.tosses}, r.tosses % 2 == 1 and {1, 0} or {0, 1})
	end
	note({"do", "TossCoin", desc(p), n})
	return table.unpack(out)
end)
rawset(Duel, "TossDice", function(p, n1, n2)
	n1 = math.type(n1) == "integer" and n1 or 1
	n2 = math.type(n2) == "integer" and n2 or 0
	local out = {}
	local r = run()
	for i = 1, math.min(n1 + n2, 3) do
		r.tosses = (r.tosses or 0) + 1
		local turned = {}
		for j = 1, #DICE do turned[j] = DICE[(j + r.tosses - 2) % #DICE + 1] end
		out[i] = ask({"dice", r.tosses}, turned)
	end
	note({"do", "TossDice", desc(p), n1, n2})
	return table.unpack(out)
end)
rawset(Duel, "RegisterEffect", function(e, p)
	if getmetatable(e) ~= EffectObj then return end
	local f = fields(e)
	f.registered = {"player", desc(p)}
	if current.initial then
		if REGISTERED then REGISTERED[#REGISTERED + 1] = e end
	else
		note({"effect", "on player", desc(p), declaration(e)})
	end
end)
-- Told to a player, not done: left out of the records.
for _, name in ipairs({"Hint", "HintSelection", "Readjust", "AdjustInstantly", "ShuffleHand",
	"ShuffleExtra", "ShuffleSetCard", "AssumeReset", "DisableShuffleCheck", "ClearOperationInfo"}) do
	rawset(Duel, name, function() end)
end
-- What the engine does and answers with how many cards it did it to.
local COUNTED = {"Destroy", "SendtoHand", "SendtoGrave", "SendtoDeck", "SendtoExtraP", "Remove",
	"SpecialSummon", "Release", "Draw", "DiscardDeck", "DiscardHand", "ChangePosition", "Overlay",
	"GetControl", "Damage", "Recover", "Sendto", "RemoveCards", "PayLPCost", "SwapControl"}
for _, name in ipairs(COUNTED) do
	rawset(Duel, name, function(...)
		local r = run()
		r.made = r.made + 1
		note({"do", name, table.unpack(descs(...))})
		return number({"done", name, r.made})
	end)
end
-- What the engine does and answers whether it did.
for _, name in ipairs({"SpecialSummonStep", "Equip", "MoveToField", "ReturnToField", "NegateActivation",
	"NegateEffect", "NegateAttack", "NegateSummon", "ChangeAttackTarget", "MoveSequence", "SSet",
	"CalculateDamage", "ChainAttack", "SwapSequence"}) do
	rawset(Duel, name, function(...)
		local r = run()
		r.made = r.made + 1
		note({"do", name, table.unpack(descs(...))})
		return ask({"done", name}, BOOL)
	end)
end

---------------------------------------------------------------------------------------------
-- Filters: the answers that make a filter true

local FORMULAS, FORMULA_KEYS, formula_depth = nil, nil, 0

function formula(f, ...)
	if f == nil then return {"any"} end
	if type(f) ~= "function" then return {"not a filter", desc(f)} end
	local extra = table.pack(...)
	local key = tostring(f) .. free(json, descs(...))
	local known = FORMULA_KEYS[key]
	if known then return {"filter", known} end
	if formula_depth >= 3 then return {"too deep"} end
	local id = #FORMULAS + 1
	FORMULA_KEYS[key] = id
	FORMULAS[id] = false
	formula_depth = formula_depth + 1
	local candidate = sym("any", {"candidate", id})
	-- The run that asks for the filter may run out of its budget while the filter is explored:
	-- the filter is then recorded as cut short, and the run stops as it would have.
	local done, runs, complete = pcall(explore, function()
		return f(candidate, table.unpack(extra, 1, extra.n))
	end, MAX_FILTER_RUNS)
	formula_depth = formula_depth - 1
	if not done then
		FORMULAS[id] = {terms = {}, runs = 0, complete = false, errors = 1, error = tostring(runs)}
		error(runs, 0)
	end
	local terms, seen, errors, first_error = {}, {}, 0, nil
	for _, r in ipairs(runs) do
		if not r.ok then
			errors = errors + 1
			first_error = first_error or tostring(r.value)
		elseif r.value then
			local term = {}
			for _, event in ipairs(r.trace) do
				if event[1] == "if" then term[#term + 1] = {event[2], event[3]} end
			end
			local k = free(json, term)
			if not seen[k] then
				seen[k] = true
				terms[#terms + 1] = term
			end
		end
	end
	FORMULAS[id] = {terms = terms, runs = #runs, complete = complete, errors = errors, error = first_error}
	return {"filter", id}
end

---------------------------------------------------------------------------------------------
-- A card's record

local function wrap_procedures()
	for _, name in ipairs({"Fusion", "Synchro", "Xyz", "Link", "Ritual", "Pendulum", "Gemini", "Spirit",
		"Auxiliary", "Equip", "Union", "Maximum", "Flip"}) do
		local t = rawget(_G, name)
		if type(t) == "table" then
			for key, f in pairs(t) do
				if type(f) == "function" and type(key) == "string" and key:match("^Add") then
					t[key] = function(...)
						local outer = #PROCEDURE_STACK == 0
						if outer and PROCEDURES then
							local args = {}
							for i = 1, select("#", ...) do
								local a = select(i, ...)
								args[i] = type(a) == "function" and formula(a) or desc(a)
							end
							PROCEDURES[#PROCEDURES + 1] = {name .. "." .. key, args}
						end
						table.insert(PROCEDURE_STACK, name .. "." .. key)
						local r = table.pack(pcall(f, ...))
						table.remove(PROCEDURE_STACK)
						if not r[1] then error(r[2], 0) end
						return table.unpack(r, 2, r.n)
					end
				end
			end
		end
	end
end

local function load_card(code)
	local name = "c" .. code
	local t = {}
	rawset(_G, name, t)
	setmetatable(t, Card)
	rawset(t, "__index", t)
	self_code, self_table = code, t
	local ok, err = pcall(Duel.LoadScript, name .. ".lua")
	self_code, self_table = nil, nil
	if not ok then return nil, tostring(err) end
	if not LOADED[name .. ".lua"] then return nil, "no script" end
	return t
end

-- An outcome: a run's events but the questions it asked, and how it ended.
local function outcome_of(r, ended)
	local events = {}
	for _, event in ipairs(r.trace) do
		if event[1] ~= "if" then events[#events + 1] = event end
	end
	return {events = events, ended = ended}
end

local function summarize(runs, complete)
	local outcomes, index, asked, asked_index = {}, {}, {}, {}
	local errors = {}
	for _, r in ipairs(runs) do
		local ended
		if not r.ok then
			ended = "error"
			errors[tostring(r.value)] = (errors[tostring(r.value)] or 0) + 1
		else
			ended = r.value == nil and "ok" or desc(r.value)
		end
		local o = outcome_of(r, ended)
		local k = json(o)
		if index[k] then
			outcomes[index[k]].runs = outcomes[index[k]].runs + 1
		elseif #outcomes < MAX_OUTCOMES then
			o.runs = 1
			outcomes[#outcomes + 1] = o
			index[k] = #outcomes
		end
		for _, event in ipairs(r.trace) do
			if event[1] == "if" then
				local g = json(event[2])
				if not asked_index[g] and #asked < 64 then
					asked_index[g] = true
					asked[#asked + 1] = event[2]
				end
			end
		end
	end
	local error_list = {}
	for message, n in pairs(errors) do error_list[#error_list + 1] = {message, n} end
	return {runs = #runs, complete = complete, outcomes = outcomes, asked = asked,
		errors = #error_list > 0 and error_list or nil}
end

-- An effect activated: its condition, its cost and target checked, then paid, chosen, resolved.
local function activation(e)
	local f = fields(e)
	return function()
		local state = run()
		state.effect, state.phase = e, "check"
		local tp = 0
		local ep = ask({"event player"}, PLAYERS)
		local rp = ask({"reason player"}, PLAYERS)
		local eg = group({{"group", {"event"}}})
		local ev, re, r = number({"event value"}), effect_sym({"reason effect"}), number({"reason"})
		if type(f.Condition) == "function" and not f.Condition(e, tp, eg, ep, ev, re, r, rp) then
			return "condition"
		end
		if type(f.Cost) == "function" and not f.Cost(e, tp, eg, ep, ev, re, r, rp, 0) then return "cost" end
		if type(f.Target) == "function" and not f.Target(e, tp, eg, ep, ev, re, r, rp, 0) then
			return "target"
		end
		note({"activated"})
		state.phase = "activate"
		if type(f.Cost) == "function" then f.Cost(e, tp, eg, ep, ev, re, r, rp, 1) end
		if type(f.Target) == "function" then f.Target(e, tp, eg, ep, ev, re, r, rp, 1) end
		note({"resolves"})
		state.phase = "resolve"
		if type(f.Operation) == "function" then f.Operation(e, tp, eg, ep, ev, re, r, rp) end
	end
end

-- A summoning procedure of the card's own (EFFECT_SPSUMMON_PROC): its condition asked of the card,
-- then the materials it chooses and what it does with them.
local function summoning(e)
	local f = fields(e)
	return function()
		local state = run()
		state.effect, state.phase = e, "check"
		local tp = 0
		local eg = group({{"group", {"event"}}})
		local ev, re, r = number({"event value"}), effect_sym({"reason effect"}), number({"reason"})
		if type(f.Condition) == "function" and not f.Condition(e, THIS) then return "condition" end
		note({"activated"})
		state.phase = "activate"
		if type(f.Target) == "function" and not f.Target(e, tp, eg, 0, ev, re, r, 0, 1, THIS) then
			return "target"
		end
		note({"resolves"})
		state.phase = "resolve"
		if type(f.Operation) == "function" then f.Operation(e, tp, eg, 0, ev, re, r, 0, THIS) end
	end
end

-- An effect that applies while it lasts: whether it does, what to and what it gives.
local function applying(e)
	local f = fields(e)
	return function()
		local state = run()
		state.effect, state.phase = e, "check"
		local tp = 0
		local subject = sym("any", {"affected"})
		if type(f.Condition) == "function" and not f.Condition(e, THIS) then return "condition" end
		if type(f.Target) == "function" then
			note({"applies to", formula(function(c) return f.Target(e, c) end)})
		end
		if type(f.Value) == "function" then
			-- Its arguments differ by the effect's code (EFFECT_SPSUMMON_CONDITION's are the
			-- summoning effect, player and type): one of each, as many as it takes.
			local info = debug.getinfo(f.Value, "u")
			local args = {subject}
			for i = 2, math.max(info.nparams - 1, 1) do args[i] = sym("any", {"value argument", i}) end
			note({"value", desc(f.Value(e, table.unpack(args)))})
		end
	end
end

local function record(code)
	local started = os.clock()
	card_started = steps
	REGISTERED, PROCEDURES, FORMULAS, FORMULA_KEYS = {}, {}, {}, {}
	formula_depth = 0
	PROCEDURE_STACK = {}
	effect_count, group_count = 0, 0
	local out = {code = code}
	local t, err = load_card(code)
	if not t then
		out.error = err
		return out
	end
	SCRIPT, SCRIPT_CODE = t, code
	THIS = card({"this"})
	local listed = {}
	for k, v in pairs(t) do
		if type(k) == "string" and k ~= "__index" and k ~= "__tostring" and type(v) ~= "function" then
			listed[k] = desc(v)
		end
	end
	if next(listed) then out.lists = listed end
	if type(t.initial_effect) ~= "function" then
		out.error = "no initial_effect"
		return out
	end
	-- initial_effect: one run, every question answered with its first answer.
	MADE_INITIALLY = {}
	local saved = current
	current = {explorer = Explorer.new(), trace = {}, run = {picks = 0, made = 0}, initial = true}
	local r = limited(t.initial_effect, THIS)
	local initial_trace = current.trace
	current = saved
	if not r[1] then out.initial_error = tostring(r[2]) end
	local card_events = {}
	for _, event in ipairs(initial_trace) do
		if event[1] ~= "if" then card_events[#card_events + 1] = event end
	end
	if #card_events > 0 then out.card = card_events end
	if #PROCEDURES > 0 then out.procedures = PROCEDURES end
	local effects = {}
	local registered = REGISTERED
	REGISTERED = nil
	-- An effect another one grants (EFFECT_TYPE_GRANT, its label object) is the card's as well.
	local listed_effects = {}
	for _, e in ipairs(registered) do listed_effects[e] = true end
	for _, e in ipairs(registered) do
		local o = fields(e).LabelObject
		if getmetatable(o) == EffectObj and not listed_effects[o] then
			listed_effects[o] = true
			fields(o).registered = {"granted by", rawget(e, "__id")}
			registered[#registered + 1] = o
		end
	end
	local state = kept()
	for _, e in ipairs(registered) do
		restore(state)
		local entry = declaration(e)
		local f = fields(e)
		local runs, complete
		if f.procedure then
			-- What a procedure registers is the procedure's: its call is recorded.
		elseif f.Code == EFFECT_SPSUMMON_PROC or f.Code == EFFECT_SPSUMMON_PROC_G then
			runs, complete = explore(summoning(e), MAX_RUNS, state)
			entry.runs = summarize(runs, complete)
		elseif type(f.Operation) == "function" or type(f.Cost) == "function" or
			((f.Type or 0) & ACTIVATED) ~= 0 then
			runs, complete = explore(activation(e), MAX_RUNS, state)
			entry.runs = summarize(runs, complete)
		elseif type(f.Value) == "function" or type(f.Target) == "function" or type(f.Condition) == "function" then
			runs, complete = explore(applying(e), MAX_RUNS, state)
			entry.runs = summarize(runs, complete)
		end
		effects[#effects + 1] = entry
	end
	out.effects = effects
	if #FORMULAS > 0 then out.filters = FORMULAS end
	out.seconds = math.floor((os.clock() - started) * 1000 + 0.5) / 1000
	if steps - card_started > CARD_BUDGET then out.budget_spent = true end
	SCRIPT, SCRIPT_CODE, THIS = nil, nil, nil
	return out
end

---------------------------------------------------------------------------------------------
-- Start: the scripts' helpers, then each card

SEARCH = {MENDED, SCRIPTS, SCRIPTS .. "/official", SCRIPTS .. "/pre-errata"}
_G.Card, _G.Duel, _G.Effect, _G.Group, _G.Debug = Card, Duel, Effect, Group, Debug
-- A card, a group and an effect are userdata in the engine: the scripts tell them from tables
-- of named arguments by it (aux.FunctionWithNamedArgs).
_G.type = function(v)
	local t = type(v)
	if t == "table" then
		local mt = getmetatable(v)
		if mt == Sym or mt == GroupObj or mt == EffectObj then return "userdata" end
	end
	return t
end
rawset(Debug, "CardToStringWrapper", function() return "card" end)
rawset(Debug, "Message", function() end)

-- Symbols through the arithmetic of math's functions.
for _, name in ipairs({"min", "max", "floor", "ceil", "abs", "tointeger"}) do
	local f = math[name]
	math[name] = function(...)
		for i = 1, select("#", ...) do
			if is_sym((select(i, ...))) then
				return number({name, table.unpack(descs(...))})
			end
		end
		return f(...)
	end
end

current = {explorer = Explorer.new(), trace = {}, run = {picks = 0, made = 0}, initial = true}
assert(Duel.LoadScript("constant.lua"), "constant.lua not found")
assert(Duel.LoadScript("utility.lua"), "utility.lua not found")
-- A Fusion Summon's own effect is the one whose materials are used where the stand-in's cards
-- cannot say which effects can use a card (they are told by card IDs, which it does not keep).
do
	local prompt = Fusion.ChainMaterialPrompt
	Fusion.ChainMaterialPrompt = function(effswithgroup, ...)
		local ok, i = pcall(prompt, effswithgroup, ...)
		if ok and effswithgroup[i] ~= nil then return i end
		return 1
	end
end
current = nil
LOCATIONS = {LOCATION_MZONE, LOCATION_SZONE, LOCATION_GRAVE, LOCATION_HAND, LOCATION_DECK,
	LOCATION_REMOVED, LOCATION_EXTRA}
POSITIONS = {POS_FACEUP_ATTACK, POS_FACEUP_DEFENSE, POS_FACEDOWN_DEFENSE}
PHASES = {PHASE_MAIN1, PHASE_BATTLE_STEP, PHASE_DAMAGE, PHASE_DAMAGE_CAL, PHASE_MAIN2, PHASE_END,
	PHASE_STANDBY, PHASE_DRAW, PHASE_BATTLE_START, PHASE_BATTLE}
DICE = {1, 2, 3, 4, 5, 6}
ACTIVATED = EFFECT_TYPE_ACTIVATE | EFFECT_TYPE_FLIP | EFFECT_TYPE_IGNITION | EFFECT_TYPE_TRIGGER_O |
	EFFECT_TYPE_TRIGGER_F | EFFECT_TYPE_QUICK_O | EFFECT_TYPE_QUICK_F
wrap_procedures()

for line in io.lines() do
	local code = tonumber(line)
	if code then
		for i = #budgets, 1, -1 do budgets[i] = nil end
		local ok, out = pcall(record, code)
		if not ok then out = {code = code, error = tostring(out)} end
		local written
		ok, written = pcall(json, out)
		if not ok then written = json({code = code, error = "the record could not be written: " .. tostring(written)}) end
		io.write(written, "\n")
		io.flush()
	end
end
