// 自訂 TF.js 層:Transformer 相關積木與 GELU
const tf = window.tf;

function glorot(seed) {
  return tf.initializers.glorotUniform({ seed });
}

export class GeluLayer extends tf.layers.Layer {
  constructor(cfg = {}) { super(cfg); }
  computeOutputShape(s) { return s; }
  call(inputs) {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      // tanh 近似版 GELU
      const c = Math.sqrt(2 / Math.PI);
      const inner = x.add(x.pow(3).mul(0.044715)).mul(c);
      return x.mul(0.5).mul(inner.tanh().add(1));
    });
  }
  static get className() { return 'GeluLayer'; }
}

export class CLSToken extends tf.layers.Layer {
  constructor(cfg = {}) { super(cfg); this.seed = cfg.seed ?? 1; }
  build(s) {
    this.cls = this.addWeight('cls', [1, 1, s[2]], 'float32', tf.initializers.randomNormal({ stddev: 0.02, seed: this.seed }));
    this.built = true;
  }
  computeOutputShape(s) { return [s[0], s[1] == null ? null : s[1] + 1, s[2]]; }
  call(inputs) {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      const c = tf.tile(this.cls.read(), [x.shape[0], 1, 1]);
      return tf.concat([c, x], 1);
    });
  }
  static get className() { return 'CLSToken'; }
}

export class PosEmbed extends tf.layers.Layer {
  constructor(cfg = {}) { super(cfg); this.seed = cfg.seed ?? 2; }
  build(s) {
    this.pos = this.addWeight('pos', [1, s[1], s[2]], 'float32', tf.initializers.randomNormal({ stddev: 0.02, seed: this.seed }));
    this.built = true;
  }
  computeOutputShape(s) { return s; }
  call(inputs) {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      return x.add(this.pos.read());
    });
  }
  static get className() { return 'PosEmbed'; }
}

export class TakeCLS extends tf.layers.Layer {
  constructor(cfg = {}) { super(cfg); }
  computeOutputShape(s) { return [s[0], s[2]]; }
  call(inputs) {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      return x.slice([0, 0, 0], [-1, 1, -1]).squeeze([1]);
    });
  }
  static get className() { return 'TakeCLS'; }
}

// 多頭自注意力:Q、K、V、輸出各一個 D×D 矩陣(不含 bias,方便講解)
export class MHSA extends tf.layers.Layer {
  constructor(cfg = {}) { super(cfg); this.heads = cfg.heads ?? 4; this.seed = cfg.seed ?? 3; }
  build(s) {
    const D = s[2];
    this.D = D;
    this.wq = this.addWeight('wq', [D, D], 'float32', glorot(this.seed));
    this.wk = this.addWeight('wk', [D, D], 'float32', glorot(this.seed + 1));
    this.wv = this.addWeight('wv', [D, D], 'float32', glorot(this.seed + 2));
    this.wo = this.addWeight('wo', [D, D], 'float32', glorot(this.seed + 3));
    this.built = true;
  }
  computeOutputShape(s) { return s; }
  _split(x, w, N) {
    const h = this.heads, dh = this.D / h;
    return tf.matMul(x.reshape([-1, this.D]), w.read())
      .reshape([-1, N, h, dh]).transpose([0, 2, 1, 3]).reshape([-1, N, dh]);
  }
  // 回傳注意力前的分數與 softmax 後的權重,形狀 [B*h, N, N]
  scoresAndWeights(x) {
    return tf.tidy(() => {
      const N = x.shape[1], dh = this.D / this.heads;
      const q = this._split(x, this.wq, N), k = this._split(x, this.wk, N);
      const scores = tf.matMul(q, k, false, true).div(Math.sqrt(dh));
      return [scores, tf.softmax(scores, -1)];
    });
  }
  call(inputs) {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      const N = x.shape[1], h = this.heads, dh = this.D / h;
      const q = this._split(x, this.wq, N), k = this._split(x, this.wk, N), v = this._split(x, this.wv, N);
      const attn = tf.softmax(tf.matMul(q, k, false, true).div(Math.sqrt(dh)), -1);
      const out = tf.matMul(attn, v).reshape([-1, h, N, dh]).transpose([0, 2, 1, 3]).reshape([-1, this.D]);
      return tf.matMul(out, this.wo.read()).reshape([-1, N, this.D]);
    });
  }
  getConfig() { return { ...super.getConfig(), heads: this.heads }; }
  static get className() { return 'MHSA'; }
}

for (const C of [GeluLayer, CLSToken, PosEmbed, TakeCLS, MHSA]) tf.serialization.registerClass(C);
