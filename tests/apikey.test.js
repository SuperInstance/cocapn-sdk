const { test } = require('node:test');
const assert = require('node:assert/strict');
const cocapn = require('..');

test('cocapn.apiKey set on the module is the key sent, as the README shows', async () => {
  let sent;
  const realFetch = global.fetch;
  global.fetch = async (url, init) => {
    sent = init.headers.Authorization;
    return new Response(JSON.stringify({ choices: [{ message: { content: 'ok' } }], model: 'm' }));
  };
  try {
    cocapn.apiKey = 'cocapn_test';
    await cocapn.chat('hi');
  } finally {
    global.fetch = realFetch;
  }
  assert.equal(sent, 'Bearer cocapn_test');
});
