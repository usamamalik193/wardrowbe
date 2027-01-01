import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { NextIntlClientProvider } from 'next-intl'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ItemDetailDialog } from '@/components/item-detail-dialog'
import { api } from '@/lib/api'
import { createQueryClient } from '@/lib/query-client'
import type { Item } from '@/lib/types'

vi.unmock('next-intl')
vi.mock('@/lib/api', async () => ({
  ...(await vi.importActual('@/lib/api')),
  api: { get: vi.fn(), post: vi.fn(), patch: vi.fn(), delete: vi.fn() },
  setAccessToken: vi.fn(),
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))
// The outfits-and-pairings list has its own tests and its own queries.
vi.mock('@/components/item-usage', () => ({ ItemUsage: () => null }))

function catalog(namespace: string) {
  return JSON.parse(readFileSync(resolve(__dirname, '..', 'messages', 'en', `${namespace}.json`), 'utf8'))
}
const wardrobe = catalog('wardrobe')
const labels = wardrobe.itemDetail

function Wrapper({ children }: { children: ReactNode }) {
  const client = createQueryClient(() => 'error')
  const all = Object.fromEntries(['wardrobe', 'constants', 'common', 'errors'].map((ns) => [ns, catalog(ns)]))
  return (
    <QueryClientProvider client={client}>
      <NextIntlClientProvider locale="en" messages={all} onError={() => {}}>
        {children}
      </NextIntlClientProvider>
    </QueryClientProvider>
  )
}

const item = {
  id: 'i1',
  type: 'shirt',
  subtype: 'oxford',
  name: 'Oxford',
  brand: 'Uniqlo',
  status: 'ready',
  favorite: false,
  primary_color: 'navy',
  colors: ['navy'],
  tags: {
    colors: ['navy'],
    primary_color: 'navy',
    pattern: 'striped',
    style: ['preppy'],
    season: ['spring'],
    size: 'M',
    logprobs_confidence: 0.66,
  },
  images: [],
  image_url: 'https://example.test/i1.jpg?x=1',
  thumbnail_url: 'https://example.test/i1-thumb.jpg',
  wear_count: 0,
  wears_since_wash: 0,
  effective_wash_interval: 3,
} as unknown as Item

function renderDialog(overrides: Partial<Item> = {}) {
  render(<ItemDetailDialog item={{ ...item, ...overrides } as Item} open onOpenChange={() => {}} />, {
    wrapper: Wrapper,
  })
}

function startEditing() {
  fireEvent.click(screen.getByTitle(labels.actions.editItem))
}

async function save() {
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(api.patch).toHaveBeenCalledTimes(1))
  return vi.mocked(api.patch).mock.calls[0][1]
}

const sizeLine = (value: string) => labels.view.size.replace('{value}', value)

describe('brand and size', () => {
  beforeEach(() => {
    vi.mocked(api.get).mockReset()
    vi.mocked(api.get).mockResolvedValue([])
    vi.mocked(api.patch).mockReset()
    vi.mocked(api.patch).mockResolvedValue(item)
  })

  it('shows both', () => {
    renderDialog()
    expect(screen.getByText('Uniqlo')).toBeInTheDocument()
    expect(screen.getByText(sizeLine('M'))).toBeInTheDocument()
  })

  it('shows no size line for an item without one', () => {
    renderDialog({ tags: { colors: [], style: [], season: [] } })
    expect(screen.queryByText(sizeLine('M'))).not.toBeInTheDocument()
  })

  it('sends only the values that changed', async () => {
    renderDialog()
    startEditing()
    fireEvent.change(screen.getByLabelText(labels.size), { target: { value: ' W32 L34 ' } })
    expect(await save()).toEqual({ tags: { size: 'W32 L34' } })
  })

  it('sends null for a cleared value, so a misread one can be removed', async () => {
    renderDialog()
    startEditing()
    fireEvent.change(screen.getByLabelText(labels.brand), { target: { value: '' } })
    fireEvent.change(screen.getByLabelText(labels.size), { target: { value: '' } })
    expect(await save()).toEqual({ brand: null, tags: { size: null } })
  })
})
