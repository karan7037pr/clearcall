/**
 * @format
 */

import React from 'react';
import ReactTestRenderer from 'react-test-renderer';
import App from '../App';

test('renders the home screen', async () => {
  let tree: ReactTestRenderer.ReactTestRenderer | undefined;
  await ReactTestRenderer.act(() => {
    tree = ReactTestRenderer.create(<App />);
  });
  const rendered = JSON.stringify(tree!.toJSON());
  expect(rendered).toContain('ClearCall');
  expect(rendered).toContain('Join call');
});
