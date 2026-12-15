import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import IndexSummary from '../IndexSummary';

describe('IndexSummary', () => {
  it('shows camera and event count', () => {
    render(<IndexSummary stats={{ camera: 'static', events_found: 12, duration: 60 }} />);
    expect(screen.getByText('Fixed camera detected · 12 events found')).toBeInTheDocument();
    expect(screen.queryByText(/Indexed/)).not.toBeInTheDocument();
  });

  it('shows moving camera and truncated coverage', () => {
    render(<IndexSummary stats={{ camera: 'moving', events_found: 1, indexed_until: 90, duration: 125 }} />);
    expect(screen.getByText('Moving camera detected · 1 event found')).toBeInTheDocument();
    expect(screen.getByText('Indexed 0:00–1:30 of 2:05')).toBeInTheDocument();
  });

  it('warns when some events have no description', () => {
    render(<IndexSummary stats={{ camera: 'static', events_found: 12, events_described: 9, duration: 60 }} />);
    expect(screen.getByText('Fixed camera detected · 12 events found')).toBeInTheDocument();
    expect(screen.getByText(
      '9 of 12 events described (free-tier limit?) — run again later for better keyword search',
    )).toBeInTheDocument();
  });

  it('shows no warning when every event is described or the count is unknown', () => {
    const { rerender } = render(
      <IndexSummary stats={{ camera: 'static', events_found: 4, events_described: 4, duration: 60 }} />,
    );
    expect(screen.queryByText(/events described/)).not.toBeInTheDocument();
    rerender(<IndexSummary stats={{ camera: 'static', events_found: 4, duration: 60 }} />);
    expect(screen.queryByText(/events described/)).not.toBeInTheDocument();
  });

  it('renders nothing without stats', () => {
    const { container } = render(<IndexSummary stats={null} />);
    expect(container).toBeEmptyDOMElement();
  });
});
