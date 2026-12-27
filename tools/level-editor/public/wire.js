// Answers with typed arrays in them, as one block of bytes: the length of the JSON, the JSON (each array a
// { $bin: [type, offset, length] }), then the arrays, each at a multiple of eight. Used on both sides.
(root => {
  const KINDS = { Uint8Array, Int8Array, Uint16Array, Int16Array, Uint32Array, Int32Array, Float32Array, Float64Array };
  const pad = n => (n + 7) & ~7;
  function encode(value) {
    const arrays = [];
    let at = 0;
    const json = new TextEncoder().encode(JSON.stringify(value, function (key) {
      const v = this[key];  // before toJSON, which Node's Buffer has
      if (!ArrayBuffer.isView(v)) return v;
      const kind = KINDS[v.constructor.name] ? v.constructor.name : 'Uint8Array', from = at;
      arrays.push([from, new Uint8Array(v.buffer, v.byteOffset, v.byteLength)]);
      at = pad(at + v.byteLength);
      return { $bin: [kind, from, v.byteLength / KINDS[kind].BYTES_PER_ELEMENT] };
    }) ?? 'null');
    const start = pad(4 + json.length), out = new Uint8Array(start + at);
    new DataView(out.buffer).setUint32(0, json.length, true);
    out.set(json, 4);
    for (const [from, bytes] of arrays) out.set(bytes, start + from);
    return out;
  }
  function decode(buffer) {
    const size = new DataView(buffer).getUint32(0, true), start = pad(4 + size);
    return JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)), (_, v) => v && v.$bin ? new KINDS[v.$bin[0]](buffer, start + v.$bin[1], v.$bin[2]) : v);
  }
  const wire = { encode, decode };
  if (typeof module === 'object') module.exports = wire; else root.smsWire = wire;
})(globalThis);
