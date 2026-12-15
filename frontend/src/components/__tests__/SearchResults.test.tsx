import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import SearchResults from '../SearchResults';
import type { SearchResponse, SearchResult } from '@/types/api';

const row = (over: Partial<SearchResult> = {}): SearchResult => ({
  kind: 'event', start: 65, end: 70, timestamp: 67, score: 1,
  verification: 'confirmed', explanation: 'A person opens the door', thumbnail_url: null, text: null,
  ...over,
});

const response = (over: Partial<SearchResponse> = {}): SearchResponse => ({
  query: 'door', video_id: 'v', mode: 'verify', found: true, indexed_until: null,
  duration: 120, results: [row()], total_results: 1, ...over,
});

describe('SearchResults', () => {
  it('renders a confirmed row with badge and range, and seeks on click', () => {
    const onSeek = vi.fn();
    render(<SearchResults response={response()} onSeek={onSeek} />);

    expect(screen.getByText('Confirmed')).toBeInTheDocument();
    expect(screen.getByText('1:05–1:10')).toBeInTheDocument();
    expect(screen.getByText('A person opens the door')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /1:05–1:10/ }));
    expect(onSeek).toHaveBeenCalledWith(67);
  });

  it('shows a single time when end is null or equals start', () => {
    render(<SearchResults response={response({
      results: [row({ end: null, start: 5, timestamp: 5 }), row({ start: 9, end: 9, timestamp: 9, explanation: 'b' })],
    })} onSeek={vi.fn()} />);
    expect(screen.getByText('0:05')).toBeInTheDocument();
    expect(screen.getByText('0:09')).toBeInTheDocument();
  });

  it('keeps possible rows out of the main list when found', () => {
    render(<SearchResults response={response({
      results: [row(), row({ verification: 'possible', explanation: 'maybe a door', start: 30, end: 33, timestamp: 31 })],
    })} onSeek={vi.fn()} />);
    const details = screen.getByText('Closest possibilities').closest('details')!;
    expect(details).not.toHaveAttribute('open');
    expect(within(details).getByText('Possible match')).toBeInTheDocument();
    expect(within(details).getByText('maybe a door')).toBeInTheDocument();
    expect(screen.getAllByText('Possible match')).toHaveLength(1);
  });

  it('shows speech and unverified rows in the main list', () => {
    render(<SearchResults response={response({
      results: [row({ kind: 'speech', verification: 'unverified', explanation: null, text: 'open the door', start: 3, end: 4, timestamp: 3 })],
    })} onSeek={vi.fn()} />);
    expect(screen.getByText('Unverified')).toBeInTheDocument();
    expect(screen.getByText(/open the door/)).toBeInTheDocument();
    expect(screen.queryByText('Closest possibilities')).not.toBeInTheDocument();
  });

  it('renders not found with possibilities in a closed details', () => {
    const onSeek = vi.fn();
    render(<SearchResults response={response({
      found: false,
      results: [row({ verification: 'possible' })],
    })} onSeek={onSeek} />);
    expect(screen.getByRole('heading', { name: 'Not found in this video' })).toBeInTheDocument();
    const details = screen.getByText('Closest possibilities').closest('details')!;
    expect(details).not.toHaveAttribute('open');
    expect(within(details).getByText('Possible match')).toBeInTheDocument();
  });

  it('renders the partial coverage copy', () => {
    render(<SearchResults response={response({ found: false, results: [], indexed_until: 90 })} onSeek={vi.fn()} />);
    expect(screen.getByRole('heading', { name: 'Not found in 0:00–1:30' })).toBeInTheDocument();
    expect(screen.queryByText('Closest possibilities')).not.toBeInTheDocument();
  });
});
