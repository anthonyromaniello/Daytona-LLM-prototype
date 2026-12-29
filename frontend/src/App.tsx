import { useCallback, useEffect, useRef, useState } from 'react'
import { loadModel, unloadModel } from './api/models'
import type { ChatEvent } from './api/types'
import { ActivityBanner, type Notice } from './components/ActivityBanner'
import { ChatView } from './components/ChatView'
import { CompareView } from './components/CompareView'
import { Composer, type ComposerHandle } from './components/Composer'
import { DetailsDrawer } from './components/DetailsDrawer'
import { BackendOffline, NoModels } from './components/EmptyStates'
import { ModelDetails } from './components/ModelDetails'
import { SettingsPanel } from './components/SettingsPanel'
import { Sidebar } from './components/Sidebar'
import { TopBar, type View } from './components/TopBar'
import { useChat } from './hooks/useChat'
import { useCompare } from './hooks/useCompare'
import { useModels } from './hooks/useModels'
import { useSettings } from './hooks/useSettings'
import { buildRequest, FALLBACK_GENERATION } from './settings/settings'

const LOADED_NOTICE_MS = 4000

const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e))

export default function App() {
  const { data, error, refresh, rescan, rescanning } = useModels()
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [notice, setNotice] = useState<Notice | null>(null)
  const [showDetails, setShowDetails] = useState(false)
  const [unloading, setUnloading] = useState(false)
  const [pinKey, setPinKey] = useState(0)
  const [view, setView] = useState<View>('chat')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const composer = useRef<ComposerHandle>(null)
  const gen = data?.generation
  const { settings, update: updateSettings, reset: resetSettings } = useSettings(gen)

  // Mirror model activity from chat streams into the banner.
  const onChatEvent = useCallback(
    (event: ChatEvent) => {
      if (event.type !== 'status') return
      switch (event.state) {
        case 'queued':
          setNotice({ kind: 'queued', model: event.model })
          break
        case 'loading':
          setNotice({ kind: 'loading', model: event.model, since: Date.now() })
          void refresh()
          break
        case 'loaded': {
          const { model, load_seconds, vram_mb, device } = event
          setNotice({ kind: 'loaded', info: { model, load_seconds, vram_mb, device } })
          void refresh()
          break
        }
        case 'generating':
          // Keep a "loaded" confirmation visible; clear queued/loading.
          setNotice((n) => (n?.kind === 'queued' || n?.kind === 'loading' ? null : n))
      }
    },
    [refresh],
  )
  const chat = useChat({ onEvent: onChatEvent, onSettled: refresh })
  const compare = useCompare({ onEvent: onChatEvent, onSettled: refresh })

  const models = data?.models ?? []
  // Until the user picks one: the resident model, else the server's default.
  const selected =
    models.find((m) => m.id === selectedId) ??
    models.find((m) => m.id === data?.loaded) ??
    models.find((m) => m.id === data?.default) ??
    models[0] ??
    null
  const connected = error === null && data !== null

  // "Loaded" confirmations fade on their own; errors stay until dismissed.
  useEffect(() => {
    if (notice?.kind !== 'loaded') return
    const id = setTimeout(() => setNotice((n) => (n === notice ? null : n)), LOADED_NOTICE_MS)
    return () => clearTimeout(id)
  }, [notice])

  // Preloading: picking a model starts loading it right away, so the first
  // message doesn't wait. Only the most recent pick updates the banner.
  const preloadSeq = useRef(0)
  const preload = useCallback(
    async (id: string) => {
      const seq = ++preloadSeq.current
      setNotice({ kind: 'loading', model: id, since: Date.now(), afterCurrent: chat.streaming || compare.running })
      void refresh()
      try {
        const result = await loadModel(id)
        if (seq === preloadSeq.current) setNotice(result.already_loaded ? null : { kind: 'loaded', info: result })
      } catch (e) {
        if (seq === preloadSeq.current) setNotice({ kind: 'error', message: errorMessage(e) })
      } finally {
        void refresh()
      }
    },
    [chat.streaming, compare.running, refresh],
  )

  const selectModel = (id: string) => {
    setSelectedId(id)
    composer.current?.focus()
    const model = models.find((m) => m.id === id)
    if (model && !model.error && data?.loaded !== id && data?.loading !== id) void preload(id)
  }

  const unload = async () => {
    setUnloading(true)
    try {
      await unloadModel()
    } catch (e) {
      setNotice({ kind: 'error', message: errorMessage(e) })
    } finally {
      setUnloading(false)
      void refresh()
    }
  }

  const send = (text: string) => {
    if (!selected) return
    chat.send(buildRequest(text, selected.id, settings))
    setPinKey((k) => k + 1)
  }

  let disabledReason: string | null = null
  if (!data && !error) disabledReason = 'Connecting to the API…'
  else if (!connected) disabledReason = 'The API is offline'
  else if (compare.running) disabledReason = 'A comparison is running — see the Compare tab'
  else if (!selected) disabledReason = 'No model selected'
  else if (selected.error) disabledReason = "This checkpoint can't be read — pick another model"

  let content
  if (!data && error) content = <BackendOffline error={error} onRetry={refresh} />
  else if (data && models.length === 0) content = <NoModels onRescan={rescan} />
  else if (view === 'compare')
    content = (
      <CompareView
        models={models}
        settings={settings}
        run={compare.run}
        running={compare.running}
        blockedReason={chat.streaming ? 'Waiting for the chat reply to finish' : !connected ? 'The API is offline' : null}
        onStart={(ids, prompts) => void compare.start(ids, prompts, settings)}
        onStop={compare.stop}
        onClear={compare.clear}
      />
    )
  else if (chat.turns.length > 0)
    content = (
      <ChatView
        turns={chat.turns}
        streaming={chat.streaming}
        onRegenerate={(turn) => selected && chat.regenerate(turn.id, buildRequest(turn.prompt, selected.id, settings))}
        onReproduce={(turn) => {
          chat.send(turn.reply.request)
          setPinKey((k) => k + 1)
        }}
        pinKey={pinKey}
      />
    )
  else if (selected) content = <div className="h-full overflow-y-auto"><ModelDetails key={selected.id} model={selected} /></div>

  return (
    <div className="flex h-full">
      <Sidebar
        data={data}
        connected={connected}
        selectedId={selected?.id ?? null}
        onSelect={selectModel}
        onRescan={rescan}
        rescanning={rescanning}
      />
      <main className="relative flex min-w-0 flex-1 flex-col bg-[radial-gradient(ellipse_80%_50%_at_50%_-10%,rgba(139,92,246,0.10),transparent)]">
        {data && error && (
          <div className="border-b border-red-500/20 bg-red-500/10 px-6 py-2 text-center text-xs text-red-200">
            Lost connection to the API — retrying… <span className="font-mono text-red-300/70">{error}</span>
          </div>
        )}
        <TopBar
          view={view}
          onViewChange={setView}
          settingsOpen={settingsOpen}
          onToggleSettings={() => setSettingsOpen((v) => !v)}
          data={data}
          selected={selected}
          hasChat={chat.turns.length > 0}
          streaming={chat.streaming}
          unloading={unloading}
          onShowDetails={() => setShowDetails(true)}
          onUnload={unload}
          onNewChat={chat.clear}
        />
        <div className="relative min-h-0 flex-1">
          <ActivityBanner notice={notice} onDismiss={() => setNotice(null)} />
          {content}
        </div>
        {view === 'chat' && (
          <Composer
            ref={composer}
            modelId={selected?.id ?? null}
            disabledReason={disabledReason}
            streaming={chat.streaming}
            onSend={send}
            onStop={chat.stop}
            mode={settings.mode === 'auto' ? undefined : settings.mode}
            maxNewTokens={settings.maxNewTokens}
          />
        )}
      </main>
      {settingsOpen && (
        <SettingsPanel
          settings={settings}
          gen={gen ?? FALLBACK_GENERATION}
          modelMode={selected?.meta?.prompt_mode}
          onChange={updateSettings}
          onReset={resetSettings}
          onClose={() => setSettingsOpen(false)}
        />
      )}
      {showDetails && selected && <DetailsDrawer model={selected} onClose={() => setShowDetails(false)} />}
    </div>
  )
}
