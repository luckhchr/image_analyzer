/**
 * Safe expression evaluator for classification rules (Pratt parser).
 * Replaces eval() to eliminate code injection risk.
 *
 * Supported variables (whitelist):
 *   L*, a*, b*         — CIELAB channels
 *   lab_l, lab_a, lab_b — alternative LAB naming
 *   ch_c               — chroma (C*)
 *   ch_h               — hue angle (h°)
 *   rgb_r, rgb_g, rgb_b — sRGB channels
 *
 * Supported operators:
 *   Comparison: >=, <=, >, <, ==, !=
 *   Logical:    &&, ||
 *   Arithmetic: +, -, *, /
 *   Grouping:   parentheses ()
 */

export interface EvalVars {
  L_star: number;
  a_star: number;
  b_star: number;
  lab_l: number;
  lab_a: number;
  lab_b: number;
  ch_c: number;
  ch_h: number;
  rgb_r: number;
  rgb_g: number;
  rgb_b: number;
}

const VARIABLE_ALIASES: Record<string, keyof EvalVars> = {
  'L*': 'L_star',
  'a*': 'a_star',
  'b*': 'b_star',
  'lab_l': 'lab_l',
  'lab_a': 'lab_a',
  'lab_b': 'lab_b',
  'ch_c': 'ch_c',
  'ch_h': 'ch_h',
  'rgb_r': 'rgb_r',
  'rgb_g': 'rgb_g',
  'rgb_b': 'rgb_b',
};

const VALID_IDENTIFIERS = new Set(Object.keys(VARIABLE_ALIASES));

// ── Token types ────────────────────────────────────────────────

type Tok = { type: string; value?: number | string };

function tokenize(input: string): Tok[] {
  const out: Tok[] = [];
  let i = 0;
  while (i < input.length) {
    if (/\s/.test(input[i])) { i++; continue; }

    // Numbers
    if (/[0-9]/.test(input[i]) || (input[i] === '.' && i + 1 < input.length && /[0-9]/.test(input[i + 1]))) {
      let num = '';
      while (i < input.length && /[0-9.]/.test(input[i])) { num += input[i]; i++; }
      out.push({ type: 'NUM', value: parseFloat(num) });
      continue;
    }

    // Two-char operators
    if (i + 1 < input.length) {
      const two = input.substr(i, 2);
      if (/==|!=|<=|>=|&&|\|\|/.test(two)) { out.push({ type: two }); i += 2; continue; }
    }

    // Single-char operators
    const single = '<>+-*/()'.includes(input[i]);
    if (single) { out.push({ type: input[i] }); i++; continue; }

    // Identifiers (letters, digits, underscore; trailing * only after a single letter like L*)
    if (/[a-zA-Z_]/.test(input[i])) {
      let id = '';
      while (i < input.length && /[a-zA-Z0-9_]/.test(input[i])) { id += input[i]; i++; }
      // Allow trailing * for known variable names (L*, a*, b*)
      if (i < input.length && input[i] === '*' && /^[a-zA-Z]$/.test(id)) {
        id += '*'; i++;
      }
      out.push({ type: 'ID', value: id });
      continue;
    }

    throw new Error(`Unexpected character '${input[i]}' at position ${i}`);
  }
  return out;
}

// ── Pratt parser (iterative, no class) ────────────────────────

interface Parser {
  tokens: Tok[];
  pos: number;
  vars: EvalVars;
}

function peek(p: Parser): Tok { return p.tokens[p.pos] || { type: 'EOF' }; }
function consume(p: Parser, expected?: string): Tok {
  const t = peek(p);
  if (expected && t.type !== expected) throw new Error(`Expected ${expected}, got ${t.type}`);
  p.pos++;
  return t;
}

// Precedence levels (higher = tighter binding)
const PREC: Record<string, number> = {
  '||': 1, '&&': 2,
  '<': 3, '>': 3, '<=': 3, '>=': 3, '==': 3, '!=': 3,
  '+': 4, '-': 4,
  '*': 5, '/': 5,
};

function isBinOp(t: Tok): boolean { return t.type in PREC; }

// Parse a primary value (number, variable, or parenthesized expression)
function parsePrimary(p: Parser): number {
  const t = peek(p);

  if (t.type === 'NUM') { consume(p); return t.value as number; }

  if (t.type === 'ID') {
    consume(p);
    const name = t.value as string;
    if (!VALID_IDENTIFIERS.has(name)) {
      throw new Error(`Unknown variable '${name}'`);
    }
    return p.vars[VARIABLE_ALIASES[name]];
  }

  // Unary minus: -expr
  if (t.type === '-') {
    consume(p);
    return -parseExpression(p, 0);
  }

  // Parenthesized expression
  if (t.type === '(') {
    consume(p); // eat '('
    const result = parseExpression(p, 0);
    consume(p, ')'); // eat ')'
    return result;
  }

  throw new Error(`Unexpected token: ${t.type}`);
}

// Pratt parser expression: parse primary values and bind with infix operators
function parseExpression(p: Parser, minPrec: number): number {
  let left = parsePrimary(p);

  while (true) {
    const t = peek(p);
    if (!isBinOp(t)) break;
    const prec = PREC[t.type];
    if (prec < minPrec) break;

    // Short-circuit: if LHS already determines result, just consume RHS tokens without evaluating
    if (t.type === '&&' && left === 0) {
      consume(p); // eat '&&'
      parseExpression(p, prec + 1); // consume RHS tokens only
      continue; // left stays 0
    }
    if (t.type === '||' && left !== 0) {
      consume(p); // eat '||'
      parseExpression(p, prec + 1); // consume RHS tokens only
      continue; // left stays truthy
    }

    consume(p); // eat operator
    const right = parseExpression(p, prec + 1);
    left = applyOp(t.type, left, right);
  }

  return left;
}

function applyOp(op: string, left: number, right: number): number {
  switch (op) {
    case '+': return left + right;
    case '-': return left - right;
    case '*': return left * right;
    case '/':
      if (right === 0) throw new Error('Division by zero');
      return left / right;
    case '>=': return left >= right ? 1 : 0;
    case '<=': return left <= right ? 1 : 0;
    case '>':  return left > right ? 1 : 0;
    case '<':  return left < right ? 1 : 0;
    case '==': return left === right ? 1 : 0;
    case '!=': return left !== right ? 1 : 0;
    // Short-circuit logical operators
    case '&&': return (left !== 0 && right !== 0) ? 1 : 0;
    case '||': return (left !== 0 || right !== 0) ? 1 : 0;
    default: throw new Error(`Unknown operator '${op}'`);
  }
}

// ── Public API ─────────────────────────────────────────────────

export function evaluateCondition(expression: string, vars: EvalVars): boolean {
  try {
    const tokens = tokenize(expression);
    if (tokens.length === 0) return false;
    const parser: Parser = { tokens, pos: 0, vars };
    const result = parseExpression(parser, 0);

    // After parsing, there should be no remaining tokens
    if (peek(parser).type !== 'EOF') {
      throw new Error('Unexpected trailing content');
    }

    return result !== 0;
  } catch (error) {
    console.warn(`[evalCondition] Failed to evaluate "${expression}":`, error instanceof Error ? error.message : error);
    return false;
  }
}

export function buildEvalVars(
  lab: { l: number; a: number; b: number },
  rgb: { r: number; g: number; b: number }
): EvalVars {
  const chC = Math.sqrt(lab.a * lab.a + lab.b * lab.b);
  const chH = (Math.atan2(lab.b, lab.a) * 180 / Math.PI + 360) % 360;

  return {
    L_star: lab.l,
    a_star: lab.a,
    b_star: lab.b,
    lab_l: lab.l,
    lab_a: lab.a,
    lab_b: lab.b,
    ch_c: chC,
    ch_h: chH,
    rgb_r: rgb.r,
    rgb_g: rgb.g,
    rgb_b: rgb.b,
  };
}
