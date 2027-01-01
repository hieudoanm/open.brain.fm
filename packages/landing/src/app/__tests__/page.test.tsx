import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import Home from '../page';

describe('Home page', () => {
  it('renders a training-focused hero with model statistics', () => {
    render(<Home />);
    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'How to train a brain foundation model across open neural modalities.',
      })
    ).toBeInTheDocument();
    expect(screen.getByText('acquisition families')).toBeInTheDocument();
    expect(screen.getByText('968')).toBeInTheDocument();
    expect(screen.getByText('75%')).toBeInTheDocument();
    expect(
      screen.getByText('Patch → mask → encode → decode → validate.')
    ).toBeInTheDocument();
  });

  it('renders all eight training steps in order', () => {
    render(<Home />);
    const titles = [
      'Define',
      'Register',
      'Standardize',
      'Tensorize',
      'Patchify',
      'Pretrain',
      'Validate',
      'Release',
    ];
    for (const title of titles) {
      expect(screen.getAllByText(title).length).toBeGreaterThanOrEqual(1);
    }
  });

  it('renders the recipe and local training sections', () => {
    const { container } = render(<Home />);
    expect(
      screen.getByRole('heading', {
        name: 'The brain foundation-model training recipe',
      })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', {
        name: 'Train the complete path locally before scaling it',
      })
    ).toBeInTheDocument();
    expect(container.textContent).toContain(
      'examples/build_neural_foundation_model.py'
    );
    expect(container.textContent).toContain('6 modalities · mean loss');
  });

  it('renders the model architecture and release-status sections', () => {
    render(<Home />);
    expect(
      screen.getByRole('heading', {
        name: 'A shared masked autoencoder over modality-specific neural patches',
      })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', {
        name: 'Know exactly what is—and is not—released',
      })
    ).toBeInTheDocument();
    expect(screen.getByText('Pretrained checkpoint')).toBeInTheDocument();
    expect(
      screen.getByText('First validated release pending')
    ).toBeInTheDocument();
  });

  it('renders training discipline, scaling workflow, and closing CTA', () => {
    render(<Home />);
    expect(
      screen.getByRole('heading', {
        name: 'Training discipline is part of the model',
      })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', {
        name: 'Scale training deliberately on explicit runners',
      })
    ).toBeInTheDocument();
    expect(screen.getAllByText('TRAIN_MODE=').length).toBeGreaterThan(0);
    expect(
      screen.getByRole('heading', {
        name: 'Train the smoke model, then scale only when the evidence says so',
      })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: 'Open source repository' })
    ).toHaveAttribute('href', 'https://github.com/hieudoanm/open.brain.fm');
  });
});
