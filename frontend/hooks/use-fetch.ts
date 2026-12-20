"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "@/lib/api";

interface State<T> {
  data: T | null;
  error: string | null;
  status: number | null;
  loading: boolean;
}

/** Minimal data-loading hook: runs `fetcher` on mount / when `key` changes. */
export function useFetch<T>(fetcher: () => Promise<T>, key: string | null) {
  const [state, setState] = useState<State<T>>({ data: null, error: null, status: null, loading: key !== null });
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const requestId = useRef(0);

  const load = useCallback(async () => {
    const id = ++requestId.current;
    setState((s) => ({ ...s, loading: true, error: null, status: null }));
    try {
      const data = await fetcherRef.current();
      if (id === requestId.current) setState({ data, error: null, status: null, loading: false });
    } catch (e) {
      if (id !== requestId.current) return;
      const err = e instanceof ApiError ? e : new ApiError("Something went wrong. Try again.", 0);
      setState((s) => ({ data: s.data, error: err.message, status: err.status, loading: false }));
    }
  }, []);

  useEffect(() => {
    if (key === null) return;
    // Reset stale data when the key changes, then load.
    setState({ data: null, error: null, status: null, loading: true });
    void load();
  }, [key, load]);

  const setData = useCallback((updater: (prev: T | null) => T | null) => {
    setState((s) => ({ ...s, data: updater(s.data) }));
  }, []);

  return { ...state, reload: load, setData };
}
