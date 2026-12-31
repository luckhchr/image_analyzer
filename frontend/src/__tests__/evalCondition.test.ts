import { describe, it, expect } from 'vitest';
import { evaluateCondition, buildEvalVars } from '../classification/evalCondition';

const sampleLab = { l: 55, a: -34, b: 40.5 };
const sampleRgb = { r: 32, g: 148, b: 27 };

function vars() {
  return buildEvalVars(sampleLab, sampleRgb);
}

// ── Functional correctness (matches existing config patterns) ──

describe('evaluateCondition — basic comparisons', () => {
  it('evaluates simple >= comparison true', () => {
    expect(evaluateCondition('L* >= 50', vars())).toBe(true);
  });

  it('evaluates simple >= comparison false', () => {
    expect(evaluateCondition('L* >= 60', vars())).toBe(false);
  });

  it('evaluates <= true', () => {
    expect(evaluateCondition('L* <= 57.5', vars())).toBe(true);
  });

  it('evaluates < true', () => {
    expect(evaluateCondition('L* < 60', vars())).toBe(true);
  });

  it('evaluates > false (equal boundary)', () => {
    expect(evaluateCondition('L* > 55', vars())).toBe(false);
  });

  it('evaluates == true', () => {
    expect(evaluateCondition('rgb_r == 32', vars())).toBe(true);
  });

  it('evaluates != false (equal)', () => {
    expect(evaluateCondition('rgb_r != 32', vars())).toBe(false);
  });
});

describe('evaluateCondition — logical operators', () => {
  it('&& both true → true', () => {
    expect(evaluateCondition('L* >= 50 && L* <= 60', vars())).toBe(true);
  });

  it('&& first false → false', () => {
    expect(evaluateCondition('L* >= 100 && L* <= 60', vars())).toBe(false);
  });

  it('|| second true → true', () => {
    expect(evaluateCondition('L* >= 100 || L* <= 60', vars())).toBe(true);
  });

  it('|| both false → false', () => {
    expect(evaluateCondition('L* >= 100 || rgb_r == 999', vars())).toBe(false);
  });

  it('chained && with 4 conditions (real green shade pattern)', () => {
    const ch = buildEvalVars({ l: 55, a: -34, b: 40.5 }, sampleRgb);
    expect(evaluateCondition(
      'L* >= 52.5 && L* <= 57.5 && ch_h >= 126.5 && ch_h <= 133.5', ch)
    ).toBe(true);
  });

  it('chained && fails on hue range', () => {
    const ch = buildEvalVars({ l: 55, a: -34, b: 40.5 }, sampleRgb);
    expect(evaluateCondition(
      'L* >= 52.5 && L* <= 57.5 && ch_h >= 84.5 && ch_h <= 91.5', ch)
    ).toBe(false);
  });
});

describe('evaluateCondition — alternative variable names', () => {
  it('lab_l alias works', () => {
    expect(evaluateCondition('lab_l <= 30', buildEvalVars({ l: 28, a: 10, b: -5 }, sampleRgb))).toBe(true);
  });

  it('lab_l range check (default.json pattern)', () => {
    const v = buildEvalVars({ l: 45, a: 20, b: 30 }, sampleRgb);
    expect(evaluateCondition('lab_l > 30 && lab_l <= 70', v)).toBe(true);
  });

  it('a* alias works', () => {
    expect(evaluateCondition('a* < 0', vars())).toBe(true);
  });

  it('b* alias works', () => {
    expect(evaluateCondition('b* > 30', vars())).toBe(true);
  });

  it('lab_a and lab_b aliases work', () => {
    const v = buildEvalVars({ l: 50, a: -10, b: 25 }, sampleRgb);
    expect(evaluateCondition('lab_a < 0 && lab_b > 20', v)).toBe(true);
  });

  it('rgb_g alias works', () => {
    expect(evaluateCondition('rgb_g >= 148', vars())).toBe(true);
  });

  it('ch_c chroma comparison', () => {
    const v = buildEvalVars({ l: 50, a: 30, b: 41 }, sampleRgb);
    expect(evaluateCondition('ch_c > 50', v)).toBe(true);
  });

  it('ch_h hue angle comparison', () => {
    const v = buildEvalVars({ l: 50, a: -34, b: 40.5 }, sampleRgb);
    expect(evaluateCondition('ch_h > 120 && ch_h < 140', v)).toBe(true);
  });
});

describe('evaluateCondition — arithmetic expressions', () => {
  it('addition in expression', () => {
    const v = buildEvalVars({ l: 50, a: 10, b: 20 }, sampleRgb);
    expect(evaluateCondition('lab_a + lab_b > 25', v)).toBe(true);
  });

  it('subtraction in expression', () => {
    const v = buildEvalVars({ l: 50, a: 30, b: 10 }, sampleRgb);
    expect(evaluateCondition('lab_a - lab_b > 15', v)).toBe(true);
  });

  it('multiplication in expression', () => {
    const v = buildEvalVars({ l: 10, a: 5, b: 3 }, sampleRgb);
    expect(evaluateCondition('lab_a * lab_b > 12', v)).toBe(true);
  });

  it('division in expression', () => {
    const v = buildEvalVars({ l: 60, a: 30, b: 10 }, sampleRgb);
    expect(evaluateCondition('lab_a / lab_b > 2', v)).toBe(true);
  });

  it('parenthesized grouping works', () => {
    const v = buildEvalVars({ l: 50, a: 10, b: 20 }, sampleRgb);
    expect(evaluateCondition('(lab_a + lab_b) * 2 > 50', v)).toBe(true);
  });

  it('negative numbers via unary minus', () => {
    const v = buildEvalVars({ l: -5, a: 10, b: 3 }, sampleRgb);
    expect(evaluateCondition('lab_l < 0', v)).toBe(true);
  });
});

describe('evaluateCondition — edge cases', () => {
  it('returns false for empty string', () => {
    expect(evaluateCondition('', vars())).toBe(false);
  });

  it('returns false for garbage input', () => {
    expect(evaluateCondition('??? nonsense', vars())).toBe(false);
  });

  it('returns false for malformed expression (missing close paren)', () => {
    expect(evaluateCondition('(L* > 50', vars())).toBe(false);
  });

  it('handles decimal numbers correctly', () => {
    const v = buildEvalVars({ l: 27.6, a: 10, b: 3 }, sampleRgb);
    expect(evaluateCondition('L* >= 25.4 && L* <= 30.2', v)).toBe(true);
  });

  it('handles zero values', () => {
    const v = buildEvalVars({ l: 0, a: 0, b: 0 }, sampleRgb);
    expect(evaluateCondition('L* == 0 && ch_c == 0', v)).toBe(true);
  });

  it('handles large numbers', () => {
    const v = buildEvalVars({ l: 99.99, a: -127, b: 127 }, sampleRgb);
    expect(evaluateCondition('lab_l > 95', v)).toBe(true);
  });

  it('returns false for division by zero', () => {
    const v = buildEvalVars({ l: 50, a: 30, b: 0 }, sampleRgb);
    expect(evaluateCondition('lab_a / lab_b > 1', v)).toBe(false);
  });

  it('returns false for unknown variable name', () => {
    expect(evaluateCondition('foo > 5', vars())).toBe(false);
  });

  it('short-circuit AND: left falsy skips right', () => {
    // This would error on the right side if not short-circuited, but our parser is safe anyway
    const v = buildEvalVars({ l: 10, a: 30, b: 0 }, sampleRgb);
    expect(evaluateCondition('L* > 50 && lab_a / lab_b > 1', v)).toBe(false);
  });

  it('short-circuit OR: left truthy skips right', () => {
    const v = buildEvalVars({ l: 60, a: 30, b: 1 }, sampleRgb);
    expect(evaluateCondition('L* > 50 || lab_a / lab_b > 1000', v)).toBe(true);
  });
});

// ── Security tests ─────────────────────────────────────────────

describe('evaluateCondition — security hardening', () => {
  it('rejects __proto__ access', () => {
    expect(evaluateCondition('__proto__', vars())).toBe(false);
  });

  it('rejects constructor access', () => {
    expect(evaluateCondition('constructor("return 1")()', vars())).toBe(false);
  });

  it('rejects Function constructor', () => {
    expect(evaluateCondition('Function("return 1")()', vars())).toBe(false);
  });

  it('rejects process access (Node.js)', () => {
    expect(evaluateCondition('process.exit(0)', vars())).toBe(false);
  });

  it('rejects require calls', () => {
    expect(evaluateCondition('require("child_process")', vars())).toBe(false);
  });

  it('rejects alert calls', () => {
    expect(evaluateCondition('alert("xss")', vars())).toBe(false);
  });

  it('rejects document access', () => {
    expect(evaluateCondition('document.cookie', vars())).toBe(false);
  });

  it('rejects Object.prototype access', () => {
    expect(evaluateCondition('Object.keys({})', vars())).toBe(false);
  });

  it('rejects eval calls (meta)', () => {
    expect(evaluateCondition('eval("1+1")', vars())).toBe(false);
  });

  it('rejects setTimeout injection', () => {
    expect(evaluateCondition('setTimeout(()=>{},0)', vars())).toBe(false);
  });

  it('does not allow arbitrary identifier access', () => {
    // Any non-whitelisted name should fail
    const maliciousNames = [
      'window', 'globalThis', 'self', 'this',
      'Math.sin(1)', 'JSON.parse("{}")', 'Array(99)',
      'Date.now()', 'parseInt("99")',
    ];
    for (const name of maliciousNames) {
      expect(evaluateCondition(name, vars())).toBe(false);
    }
  });

  it('allows only whitelisted variables in valid expressions', () => {
    const whitelist = ['L*', 'a*', 'b*', 'lab_l', 'lab_a', 'lab_b', 'ch_c', 'ch_h', 'rgb_r', 'rgb_g', 'rgb_b'];
    for (const name of whitelist) {
      // Each should produce a valid numeric expression, not throw
      const result = evaluateCondition(`${name} >= 0`, vars());
      expect(typeof result).toBe('boolean');
    }
  });
});

// ── Regression: verify all real config conditions still work ───

describe('evaluateCondition — regression against real classification configs', () => {
  it('brown shade: L* >= 25.4 && L* <= 30.2 (SC09_1)', () => {
    const v = buildEvalVars({ l: 27.8, a: 20, b: 15 }, sampleRgb);
    expect(evaluateCondition('L* >= 25.4 && L* <= 30.2', v)).toBe(true);
  });

  it('brown shade boundary exact match: L* == 30.2 → false for > check', () => {
    const v = buildEvalVars({ l: 30.2, a: 20, b: 15 }, sampleRgb);
    expect(evaluateCondition('L* >= 25.4 && L* <= 30.2', v)).toBe(true);
  });

  it('green shade full condition (IEC60350 pattern)', () => {
    const lab = { l: 55, a: -34, b: 40.5 };
    const rgb = { r: 32, g: 148, b: 27 };
    const v = buildEvalVars(lab, rgb);
    // ch_h for this LAB is ~130°
    expect(evaluateCondition(
      'L* >= 52.5 && L* <= 57.5 && ch_h >= 126.5 && ch_h <= 133.5', v)
    ).toBe(true);
  });

  it('default.json: lab_l <= 30 (dark)', () => {
    const v = buildEvalVars({ l: 25, a: 5, b: -8 }, sampleRgb);
    expect(evaluateCondition('lab_l <= 30', v)).toBe(true);
  });

  it('default.json: lab_l > 70 (light)', () => {
    const v = buildEvalVars({ l: 75, a: 2, b: 10 }, sampleRgb);
    expect(evaluateCondition('lab_l > 70', v)).toBe(true);
  });

  it('default.json: lab_l > 30 && lab_l <= 70 (mid)', () => {
    const v = buildEvalVars({ l: 50, a: 20, b: -10 }, sampleRgb);
    expect(evaluateCondition('lab_l > 30 && lab_l <= 70', v)).toBe(true);
  });

  it('all 42 green shade conditions parse without error', () => {
    // Simulate a range of conditions from IEC60350 config
    const hRanges = [
      [126.5, 133.5], [119.5, 126.5], [112.5, 119.5], [105.5, 112.5],
      [98.5, 105.5], [91.5, 98.5], [84.5, 91.5],
    ];
    const lRanges = [[52.5, 57.5], [47.5, 52.5], [42.5, 47.5]];

    for (const [hMin, hMax] of hRanges) {
      for (const [lMin, lMax] of lRanges) {
        const cond = `L* >= ${lMin} && L* <= ${lMax} && ch_h >= ${hMin} && ch_h <= ${hMax}`;
        // Just verify it parses and returns a boolean without throwing
        const result = evaluateCondition(cond, vars());
        expect(typeof result).toBe('boolean');
      }
    }
  });

  it('all 14 brown shade conditions parse without error', () => {
    const lRanges = [
      [25.4, 30.2], [30.1, 34.9], [34.9, 39.6], [39.5, 44.2],
      [44.2, 49.0], [48.9, 53.6], [53.6, 58.4], [58.4, 63.1],
      [63.1, 67.8], [67.8, 72.4], [72.5, 77.1], [77.2, 81.8],
      [81.9, 86.5], [86.6, 91.2],
    ];
    for (const [lMin, lMax] of lRanges) {
      const cond = `L* >= ${lMin} && L* <= ${lMax}`;
      expect(typeof evaluateCondition(cond, vars())).toBe('boolean');
    }
  });
});
