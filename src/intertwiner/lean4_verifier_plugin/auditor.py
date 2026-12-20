from __future__ import annotations

# =============================================================================
# Gate 3: Out-of-Process Native Lean 4 Publication Auditor (Audit/PublicationAudit.lean)
#
# Built as a standalone `lean_exe` (`supportInterpreter = true`) so `import Lean`
# never pollutes the published proof `.olean`s under `IntertwinerProofs`.
# Loads compiled `.olean`s via `Lean.importModules` (trustLevel := 0) and runs:
#   1. Exhaustive transitive axiom audit (`Lean.CollectAxioms.collect`) on every
#      theorem and definition matching the configured prefixes.
#   2. Guard-aware junk-value audit (`MetaM` `Expr` traversal on theorem types)
#      catching unguarded division, unguarded `Nat` subtraction, and `!` lookups.
# =============================================================================

LEAN4_PUBLICATION_AUDITOR_SOURCE = r"""import Lean

open Lean Meta

namespace PublicationAudit

def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

structure JunkFinding where
  decl : String
  kind : String
  detail : String
  deriving Repr

structure AuditConfig where
  strictGuards : Bool := false
  prefixes : List String := []
  rootModule : Name := `IntertwinerProofs

def parseArgs (args : List String) : IO AuditConfig := do
  let rec go (rest : List String) (cfg : AuditConfig) : IO AuditConfig := do
    match rest with
    | [] => pure cfg
    | "--strict-guards" :: tail => go tail { cfg with strictGuards := true }
    | "--prefix" :: p :: tail => go tail { cfg with prefixes := cfg.prefixes ++ [p] }
    | [modStr] => pure { cfg with rootModule := modStr.toName }
    | flag :: _ => throw (IO.userError s!"Unknown argument: {flag}")
  let cfg ← go args {}
  pure cfg

def hasMatchingPrefix (prefixes : List String) (n : Name) : Bool :=
  let s := n.toString
  prefixes.any (fun p => s.startsWith p)

def belongsToRootModule (env : Environment) (rootMod : Name) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | none => false
  | some idx =>
    let i := idx.toNat
    if h : i < env.header.moduleNames.size then
      let modName := env.header.moduleNames[i]
      let rootStr := rootMod.toString
      let modStr := modName.toString
      modName == rootMod || modStr.startsWith (rootStr ++ ".")
    else
      false

def isSelectedDecl (env : Environment) (cfg : AuditConfig) (n : Name) : Bool :=
  if cfg.prefixes.isEmpty then
    belongsToRootModule env cfg.rootModule n
  else
    hasMatchingPrefix cfg.prefixes n

def isInternalDecl (n : Name) : Bool :=
  let s := n.toString
  n.isInternal || (s.splitOn "._").length > 1 || s.endsWith ".match_1"

partial def natLit? (e : Expr) : Option Nat :=
  match e.consumeMData with
  | .lit (.natVal n) => some n
  | _ =>
    let fn := e.getAppFn
    let args := e.getAppArgs
    if fn.isConstOf ``OfNat.ofNat && args.size >= 2 then
      match args[1]!.consumeMData with
      | .lit (.natVal n) => some n
      | _ => none
    else if fn.isConstOf ``Nat.zero then
      some 0
    else if fn.isConstOf ``Nat.succ && args.size == 1 then
      (natLit? args[0]!).map (· + 1)
    else
      none

partial def intLit? (e : Expr) : Option Int :=
  let e' := e.consumeMData
  match natLit? e' with
  | some n => some (Int.ofNat n)
  | none =>
    let fn := e'.getAppFn
    let args := e'.getAppArgs
    if fn.isConstOf ``Int.ofNat && args.size == 1 then
      (natLit? args[0]!).map Int.ofNat
    else if fn.isConstOf ``Int.negSucc && args.size == 1 then
      (natLit? args[0]!).map Int.negSucc
    else if fn.isConstOf ``Neg.neg && args.size >= 1 then
      (intLit? args[args.size - 1]!).map (fun k => -k)
    else
      none

def isNonZeroLiteral (e : Expr) : Bool :=
  match intLit? e with
  | some k => k != 0
  | none => false

def isPosLiteral (e : Expr) : Bool :=
  match intLit? e with
  | some k => k > 0
  | none => false

def isNegLiteral (e : Expr) : Bool :=
  match intLit? e with
  | some k => k < 0
  | none => false

def isNonNegLiteral (e : Expr) : Bool :=
  match intLit? e with
  | some k => k >= 0
  | none => false

def isNonPosLiteral (e : Expr) : Bool :=
  match intLit? e with
  | some k => k <= 0
  | none => false

def isZeroLiteral (e : Expr) : Bool :=
  match intLit? e with
  | some k => k == 0
  | none => false

partial def splitConj (h : Expr) : List Expr :=
  let h' := h.consumeMData
  let fn := h'.getAppFn
  let args := h'.getAppArgs
  if fn.isConstOf ``And && args.size == 2 then
    splitConj args[0]! ++ splitConj args[1]!
  else
    [h']

def exprEq (a b : Expr) : Bool :=
  a.consumeMData == b.consumeMData

def hypGuardsNonZero (denom : Expr) (h : Expr) : Bool :=
  let h' := h.consumeMData
  let fn := h'.getAppFn
  let args := h'.getAppArgs
  -- Ne denom 0 or Ne 0 denom
  if fn.isConstOf ``Ne && args.size >= 3 then
    let lhs := args[args.size - 2]!
    let rhs := args[args.size - 1]!
    (exprEq lhs denom && isZeroLiteral rhs) || (exprEq rhs denom && isZeroLiteral lhs)
  else if fn.isConstOf ``Not && args.size == 1 then
    let inner := args[0]!.consumeMData
    let ifn := inner.getAppFn
    let iargs := inner.getAppArgs
    if ifn.isConstOf ``Eq && iargs.size >= 3 then
      let lhs := iargs[iargs.size - 2]!
      let rhs := iargs[iargs.size - 1]!
      (exprEq lhs denom && isZeroLiteral rhs) || (exprEq rhs denom && isZeroLiteral lhs)
    else false
  -- LT.lt (0 <= c < denom  OR  denom < c <= 0)
  else if fn.isConstOf ``LT.lt && args.size >= 4 then
    let lhs := args[args.size - 2]!
    let rhs := args[args.size - 1]!
    (exprEq rhs denom && isNonNegLiteral lhs) || (exprEq lhs denom && isNonPosLiteral rhs)
  -- GT.gt (denom > c >= 0  OR  0 >= c > denom)
  else if fn.isConstOf ``GT.gt && args.size >= 4 then
    let lhs := args[args.size - 2]!
    let rhs := args[args.size - 1]!
    (exprEq lhs denom && isNonNegLiteral rhs) || (exprEq rhs denom && isNonPosLiteral lhs)
  -- LE.le (0 < c <= denom  OR  denom <= c < 0); rejects (-1 : Int) <= denom!
  else if fn.isConstOf ``LE.le && args.size >= 4 then
    let lhs := args[args.size - 2]!
    let rhs := args[args.size - 1]!
    (exprEq rhs denom && isPosLiteral lhs) || (exprEq lhs denom && isNegLiteral rhs)
  -- GE.ge (denom >= c > 0  OR  0 > c >= denom)
  else if fn.isConstOf ``GE.ge && args.size >= 4 then
    let lhs := args[args.size - 2]!
    let rhs := args[args.size - 1]!
    (exprEq lhs denom && isPosLiteral rhs) || (exprEq rhs denom && isNegLiteral lhs)
  else
    false

def hypGuardsNatSub (lhs rhs : Expr) (h : Expr) : Bool :=
  let h' := h.consumeMData
  let fn := h'.getAppFn
  let args := h'.getAppArgs
  if (fn.isConstOf ``LE.le || fn.isConstOf ``LT.lt) && args.size >= 4 then
    let a := args[args.size - 2]!
    let b := args[args.size - 1]!
    (exprEq a rhs && exprEq b lhs)
      || (natLit? rhs == some 1 && fn.isConstOf ``LT.lt && isZeroLiteral a && exprEq b lhs)
  else if (fn.isConstOf ``GE.ge || fn.isConstOf ``GT.gt) && args.size >= 4 then
    let a := args[args.size - 2]!
    let b := args[args.size - 1]!
    (exprEq a lhs && exprEq b rhs)
      || (natLit? rhs == some 1 && fn.isConstOf ``GT.gt && exprEq a lhs && isZeroLiteral b)
  else if natLit? rhs == some 1 then
    hypGuardsNonZero lhs h'
  else
    false

def isNatType (e : Expr) : Bool :=
  e.consumeMData.isConstOf ``Nat

partial def auditExpr (declStr : String) (hyps : List Expr) (e : Expr) : MetaM (List JunkFinding) := do
  let e' := e.consumeMData
  match e' with
  | .forallE n dom body bi =>
    let domFindings ← auditExpr declStr hyps dom
    let domIsProp ← isProp dom
    let hyps' := if domIsProp then hyps ++ splitConj dom else hyps
    withLocalDecl n bi dom fun fvar => do
      let bodyFindings ← auditExpr declStr hyps' (body.instantiate1 fvar)
      pure (domFindings ++ bodyFindings)
  | .lam n dom body bi =>
    let domFindings ← auditExpr declStr hyps dom
    withLocalDecl n bi dom fun fvar => do
      let bodyFindings ← auditExpr declStr hyps (body.instantiate1 fvar)
      pure (domFindings ++ bodyFindings)
  | .letE n ty val body _ =>
    let tyF ← auditExpr declStr hyps ty
    let valF ← auditExpr declStr hyps val
    withLetDecl n ty val fun fvar => do
      let bodyF ← auditExpr declStr hyps (body.instantiate1 fvar)
      pure (tyF ++ valF ++ bodyF)
  | .app .. =>
    let fn := e'.getAppFn
    let args := e'.getAppArgs
    let mut findings : List JunkFinding := []
    if (fn.isConstOf ``HDiv.hDiv && args.size >= 6)
        || (fn.isConstOf ``Div.div && args.size >= 4)
        || (fn.isConstOf ``Nat.div && args.size >= 2)
        || (fn.isConstOf ``Int.ediv && args.size >= 2)
        || (fn.isConstOf ``Int.tdiv && args.size >= 2)
        || (fn.isConstOf ``HMod.hMod && args.size >= 6) then
      let denom := args[args.size - 1]!
      if !isNonZeroLiteral denom && !hyps.any (hypGuardsNonZero denom) then
        findings := findings ++ [{ decl := declStr, kind := "UNGUARDED_DIV", detail := s!"division/mod with unguarded denominator: {denom}" }]
    else if (fn.isConstOf ``HSub.hSub && args.size >= 6 && isNatType args[0]!) || (fn.isConstOf ``Nat.sub && args.size >= 2) then
      let lhs := args[args.size - 2]!
      let rhs := args[args.size - 1]!
      let litOk := match natLit? lhs, natLit? rhs with
        | some a, some b => b <= a
        | _, _ => false
      if !litOk && !hyps.any (hypGuardsNatSub lhs rhs) then
        findings := findings ++ [{ decl := declStr, kind := "UNGUARDED_NAT_SUB", detail := s!"Nat subtraction without rhs <= lhs guard: {lhs} - {rhs}" }]
    else if fn.isConstOf ``Nat.pred && args.size >= 1 then
      let arg := args[args.size - 1]!
      if !isPosLiteral arg && !hyps.any (hypGuardsNonZero arg) then
        findings := findings ++ [{ decl := declStr, kind := "UNGUARDED_NAT_SUB", detail := s!"Nat.pred without positive guard: {arg}" }]
    else if fn.isConstOf ``Int.toNat && args.size >= 1 then
      let arg := args[args.size - 1]!
      if !isNonNegLiteral arg then
        findings := findings ++ [{ decl := declStr, kind := "UNGUARDED_NAT_SUB", detail := s!"Int.toNat truncates negatives to 0: {arg}" }]
    else if fn.isConstOf `GetElem!.getElem! || fn.isConstOf `List.get! || fn.isConstOf `Array.get! then
      findings := findings ++ [{ decl := declStr, kind := "PARTIAL_GET_BANG", detail := s!"partial panicking lookup `{fn}` in theorem type" }]
    let fnF ← auditExpr declStr hyps fn
    let mut argF : List JunkFinding := []
    for a in args do
      argF := argF ++ (← auditExpr declStr hyps a)
    pure (findings ++ fnF ++ argF)
  | _ => pure []

def jsonEscape (s : String) : String :=
  let s := s.replace "\\" "\\\\"
  let s := s.replace "\"" "\\\""
  let s := s.replace "\n" "\\n"
  let s := s.replace "\r" "\\r"
  s.replace "\t" "\\t"

def jsonStr (s : String) : String :=
  "\"" ++ jsonEscape s ++ "\""

def jsonStrList (xs : List String) : String :=
  "[" ++ String.intercalate ", " (xs.map jsonStr) ++ "]"

def runAudit (cfg : AuditConfig) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := cfg.rootModule }] {} (trustLevel := 0)
  let mut checkedDecls : Nat := 0
  let mut checkedTheorems : Nat := 0
  let mut axiomsUsed : List String := []
  let mut forbiddenEntries : List (String × List String) := []
  let mut junkFindings : List JunkFinding := []

  let metaCtx : Core.Context := { fileName := "<publication_audit>", fileMap := default }
  let metaState : Core.State := { env := env }

  let allConstants : List (Name × ConstantInfo) :=
    env.constants.fold (init := []) fun acc name cinfo => (name, cinfo) :: acc
  for (name, cinfo) in allConstants do
    if !isSelectedDecl env cfg name || isInternalDecl name then
      continue
    let isThm := match cinfo with | .thmInfo _ => true | _ => false
    let isDef := match cinfo with | .defnInfo _ => true | _ => false
    let isAxiomOrOpaque := match cinfo with | .axiomInfo _ => true | .opaqueInfo _ => true | _ => false
    if isAxiomOrOpaque then
      checkedDecls := checkedDecls + 1
      forbiddenEntries := forbiddenEntries ++ [(name.toString, [name.toString])]
      continue
    if !isThm && !isDef then
      continue
    checkedDecls := checkedDecls + 1
    let (axArr, _) ← (Lean.collectAxioms name : CoreM (Array Name)).toIO metaCtx metaState
    let mut bad : List String := []
    for ax in axArr do
      let axStr := ax.toString
      if !axiomsUsed.contains axStr then
        axiomsUsed := axiomsUsed ++ [axStr]
      if !allowedAxioms.contains ax then
        bad := bad ++ [axStr]
    if !bad.isEmpty then
      forbiddenEntries := forbiddenEntries ++ [(name.toString, bad)]
    if isThm then
      checkedTheorems := checkedTheorems + 1
      let (findings, _) ← ((auditExpr name.toString [] cinfo.type).run' {}).toIO metaCtx metaState
      junkFindings := junkFindings ++ findings
    else if let .defnInfo di := cinfo then
      let (valFindings, _) ← ((auditExpr name.toString [] di.value).run' {}).toIO metaCtx metaState
      let nonPrelude := !name.toString.startsWith "PhysicsBlackboard."
      if nonPrelude then
        junkFindings := junkFindings ++ valFindings

  let ok := checkedTheorems > 0 && forbiddenEntries.isEmpty && (!cfg.strictGuards || junkFindings.isEmpty)
  let forbiddenJson :=
    "{" ++ String.intercalate ", " (forbiddenEntries.map fun (k, vs) => s!"{jsonStr k}: {jsonStrList vs}") ++ "}"
  let junkJson :=
    "[" ++ String.intercalate ", " (junkFindings.map fun f =>
      "{" ++ s!"\"decl\": {jsonStr f.decl}, \"kind\": {jsonStr f.kind}, \"detail\": {jsonStr f.detail}" ++ "}") ++ "]"
  let payload :=
    "{"
    ++ s!"\"ok\": {if ok then "true" else "false"}, "
    ++ s!"\"root\": {jsonStr cfg.rootModule.toString}, "
    ++ s!"\"strict_guards\": {if cfg.strictGuards then "true" else "false"}, "
    ++ s!"\"checked_declarations\": {checkedDecls}, "
    ++ s!"\"checked_theorems\": {checkedTheorems}, "
    ++ s!"\"axioms_used\": {jsonStrList axiomsUsed}, "
    ++ s!"\"forbidden_axioms\": {forbiddenJson}, "
    ++ s!"\"junk_value_findings\": {junkJson}"
    ++ "}"
  IO.println payload
  pure (if ok then 0 else 1)

end PublicationAudit

def main (args : List String) : IO UInt32 := do
  let cfg ← PublicationAudit.parseArgs args
  PublicationAudit.runAudit cfg
"""

__all__ = ["LEAN4_PUBLICATION_AUDITOR_SOURCE"]
