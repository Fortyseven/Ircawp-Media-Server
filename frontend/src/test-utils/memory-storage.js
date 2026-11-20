// An in-memory Storage for component tests. Newer Node versions expose their
// own `localStorage` global that throws without --localstorage-file and
// shadows jsdom's, so tests install this instead (vi.stubGlobal).
export function memoryStorage() {
    const data = new Map();
    return {
        getItem: (key) => (data.has(key) ? data.get(key) : null),
        setItem: (key, value) => void data.set(String(key), String(value)),
        removeItem: (key) => void data.delete(key),
        clear: () => data.clear(),
        key: (index) => [...data.keys()][index] ?? null,
        get length() {
            return data.size;
        },
    };
}
