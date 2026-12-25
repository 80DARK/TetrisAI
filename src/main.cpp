#include <windows.h>
#include <gdiplus.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

#include "crack_runner.hpp"
#include "ga.hpp"
#include "renderer.hpp"

static EvolutionManager* g_evo = nullptr;
static GmLiveRunner* g_gm = nullptr;
static CrackLiveRunner* g_pro = nullptr;
static CrackLiveRunner* g_crack = nullptr;
static PolicyCnnLiveRunner* g_policy = nullptr;
static DashboardRenderer* g_renderer = nullptr;
static TetrisGame g_humanGame;
static std::vector<int> g_humanSeq;
static AppUiState g_ui;

static constexpr UINT_PTR TIMER_ID = 1;
static std::chrono::steady_clock::time_point g_lastTick;
static std::chrono::steady_clock::time_point g_lastHumanGrav;
static double g_simAccum = 0.0;

void resetHumanGame() {
    uint32_t seed = static_cast<uint32_t>(
        std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFFFu);
    g_humanSeq = createPieceSequence(seed, 500);
    g_humanGame.reset(&g_humanSeq, 999, false);
    g_lastHumanGrav = std::chrono::steady_clock::now();
}

void setStatus(const std::wstring& msg) { g_ui.statusText = msg; }

void handleButtonClick(HWND hwnd, ButtonId id) {
    if (id == ButtonId::None) return;

    switch (id) {
        case ButtonId::ModeGm:
            g_ui.mode = AppMode::GmCnn;
            g_ui.paused = false;
            setStatus(g_gm->loaded ? L"IA Gran Maestro v2 activa (models/cerebro_gm.tne)." : L"Falta models/cerebro_gm.tne.");
            break;
        case ButtonId::ModePro:
            g_ui.mode = AppMode::ProCnn;
            g_ui.paused = false;
            setStatus(g_pro->loaded ? L"IA Pro activa (models/cerebro_pro.tne)." : L"Falta models/cerebro_pro.tne.");
            break;
        case ButtonId::ModeCrack:
            g_ui.mode = AppMode::CrackCnn;
            g_ui.paused = false;
            setStatus(g_crack->loaded ? L"Supervivencia activa (models/cerebro_crack.tne)." : L"Falta models/cerebro_crack.tne.");
            break;
        case ButtonId::ModePolicy:
            g_ui.mode = AppMode::PolicyCnn;
            g_ui.paused = false;
            setStatus(g_policy->loaded ? L"Frame CNN activa (models/mejor_cerebro.tne)." : L"Falta models/mejor_cerebro.tne.");
            break;
        case ButtonId::ModeEvo:
            g_ui.mode = AppMode::Evolution;
            g_ui.paused = false;
            setStatus(L"Modo Evolución (36 agentes desde Gen 1).");
            break;
        case ButtonId::ModeHuman:
            g_ui.mode = AppMode::Human;
            resetHumanGame();
            setStatus(L"Modo jugador: Flechas, Z y Espacio.");
            break;
        case ButtonId::PlayPause:
            g_ui.paused = !g_ui.paused;
            setStatus(g_ui.paused ? L"En pausa." : L"Reanudado.");
            break;
        case ButtonId::Speed1:
            g_ui.speedMode = 1; g_ui.paused = false;
            setStatus(L"Velocidad base 1× (acelera con el nivel).");
            break;
        case ButtonId::Speed4:
            g_ui.speedMode = 4; g_ui.paused = false;
            setStatus(L"Velocidad base 4× (acelera con el nivel).");
            break;
        case ButtonId::Speed16:
            g_ui.speedMode = 16; g_ui.paused = false;
            setStatus(L"Velocidad base 16×.");
            break;
        case ButtonId::SpeedTurbo:
            g_ui.speedMode = 0; g_ui.paused = false;
            setStatus(L"Modo TURBO activado.");
            break;
        case ButtonId::NextGen: {
            int startGen = g_evo->generation;
            int guard = 0;
            while (g_evo->generation == startGen && guard < TetrisConst::MAX_STEPS_PER_GAME + 5) {
                g_evo->stepAll();
                ++guard;
            }
            if (g_ui.followBest) g_ui.inspectedIndex = g_evo->getBestAliveIndex();
            wchar_t buf[96];
            std::swprintf(buf, 96, L"Gen %d lista · Récord: %.0f fit | %dL",
                          g_evo->generation, g_evo->bestEverFitness, g_evo->bestEverLines);
            setStatus(buf);
            break;
        }
        case ButtonId::FollowBest:
            g_ui.followBest = !g_ui.followBest;
            if (g_ui.followBest) g_ui.inspectedIndex = g_evo->getBestAliveIndex();
            setStatus(g_ui.followBest ? L"Auto-líder activado." : L"Agente fijado.");
            break;
        case ButtonId::ToggleFitness:
            g_evo->shapedFitness = !g_evo->shapedFitness;
            setStatus(g_evo->shapedFitness ? L"Fit: Progreso filas." : L"Fit: Estricto puro.");
            break;
        case ButtonId::MutDown:
            g_evo->mutationRate = std::max(0.01f, g_evo->mutationRate - 0.02f);
            setStatus(L"Mutación reducida.");
            break;
        case ButtonId::MutUp:
            g_evo->mutationRate = std::min(0.40f, g_evo->mutationRate + 0.02f);
            setStatus(L"Mutación aumentada.");
            break;
        case ButtonId::HumanRestart:
            resetHumanGame();
            setStatus(L"Nueva partida iniciada.");
            break;
        case ButtonId::HumanExit:
            g_ui.mode = g_gm->loaded ? AppMode::GmCnn : (g_pro->loaded ? AppMode::ProCnn : AppMode::CrackCnn);
            setStatus(L"Volviendo al modo IA.");
            break;
        case ButtonId::Reset:
            if (g_ui.mode == AppMode::GmCnn) {
                g_gm->startNewGame();
                setStatus(L"Nueva partida de IA GM v2.");
            } else if (g_ui.mode == AppMode::ProCnn) {
                g_pro->startNewGame();
                setStatus(L"Nueva partida de IA Pro.");
            } else if (g_ui.mode == AppMode::CrackCnn) {
                g_crack->startNewGame();
                setStatus(L"Nueva partida de Supervivencia.");
            } else if (g_ui.mode == AppMode::PolicyCnn) {
                g_policy->startNewGame();
                setStatus(L"Nueva partida de Frame CNN.");
            } else if (g_ui.mode == AppMode::Human) {
                resetHumanGame();
                setStatus(L"Nueva partida iniciada.");
            } else {
                g_evo->reset();
                g_ui.inspectedIndex = 0;
                g_ui.followBest = true;
                setStatus(L"Evolución reiniciada en Gen 1.");
            }
            break;
        default: break;
    }

    InvalidateRect(hwnd, nullptr, FALSE);
}

static int getCurrentLevel() {
    if (g_ui.mode == AppMode::GmCnn) return g_gm->game.level;
    if (g_ui.mode == AppMode::ProCnn) return g_pro->game.level;
    if (g_ui.mode == AppMode::CrackCnn) return g_crack->game.level;
    if (g_ui.mode == AppMode::PolicyCnn) return g_policy->game.level;
    if (g_ui.mode == AppMode::Human) return g_humanGame.level;
    return 0;
}

void updateSimulation(HWND hwnd) {
    auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - g_lastTick).count();
    g_lastTick = now;
    if (dt > 0.1) dt = 0.1;

    if (g_ui.mode == AppMode::Human && g_humanGame.alive) {
        if (g_humanGame.pieceIndex + 10 >= static_cast<int>(g_humanSeq.size())) {
            extendPieceSequence(g_humanSeq, 9999u, 200);
        }
        // Caída más rápida conforme sube el nivel del jugador
        double dropInterval = std::max(0.08, 0.48 - g_humanGame.level * 0.045);
        if (std::chrono::duration<double>(now - g_lastHumanGrav).count() >= dropInterval) {
            g_lastHumanGrav = now;
            if (g_humanGame.canPlace(g_humanGame.activeType, g_humanGame.activeRot,
                                     g_humanGame.activeX, g_humanGame.activeY + 1)) {
                ++g_humanGame.activeY;
            } else {
                g_humanGame.lockPiece();
            }
        }
        InvalidateRect(hwnd, nullptr, FALSE);
        return;
    }

    if (!g_ui.paused) {
        if (g_ui.speedMode == 0) {
            auto deadline = now + std::chrono::milliseconds(14);
            int guard = 0;
            while (std::chrono::steady_clock::now() < deadline && guard < 1800) {
                if (g_ui.mode == AppMode::GmCnn) g_gm->stepFrame();
                else if (g_ui.mode == AppMode::ProCnn) g_pro->stepFrame();
                else if (g_ui.mode == AppMode::CrackCnn) g_crack->stepFrame();
                else if (g_ui.mode == AppMode::PolicyCnn) g_policy->stepFrame();
                else g_evo->stepAll();
                ++guard;
            }
        } else {
            // La velocidad visual escala ligeramente con el nivel en los modos IA
            double levelBoost = (g_ui.mode == AppMode::Evolution)
                                ? 1.0
                                : std::min(3.2, 1.0 + static_cast<double>(getCurrentLevel()) * 0.14);
            double stepsPerSec = 9.0 * static_cast<double>(g_ui.speedMode) * levelBoost;
            g_simAccum += dt * stepsPerSec;
            int ran = 0;
            while (g_simAccum >= 1.0 && ran < 96) {
                if (g_ui.mode == AppMode::GmCnn) g_gm->stepFrame();
                else if (g_ui.mode == AppMode::ProCnn) g_pro->stepFrame();
                else if (g_ui.mode == AppMode::CrackCnn) g_crack->stepFrame();
                else if (g_ui.mode == AppMode::PolicyCnn) g_policy->stepFrame();
                else g_evo->stepAll();
                g_simAccum -= 1.0;
                ++ran;
            }
            if (g_simAccum > 4.0) g_simAccum = 0.0;
        }
    }

    if (g_ui.mode == AppMode::Evolution && g_ui.followBest) {
        g_ui.inspectedIndex = g_evo->getBestAliveIndex();
    }

    InvalidateRect(hwnd, nullptr, FALSE);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;

        case WM_TIMER:
            if (wParam == TIMER_ID) updateSimulation(hwnd);
            return 0;

        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc;
            GetClientRect(hwnd, &rc);
            g_renderer->render(hdc, rc.right - rc.left, rc.bottom - rc.top,
                               *g_evo, *g_gm, *g_pro, *g_crack, *g_policy, g_humanGame, g_ui);
            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_MOUSEMOVE: {
            int mx = static_cast<int>(static_cast<short>(LOWORD(lParam)));
            int my = static_cast<int>(static_cast<short>(HIWORD(lParam)));
            ButtonId b = g_renderer->hitTestButton(mx, my);
            int a = (g_ui.mode == AppMode::Evolution) ? g_renderer->hitTestBoard(mx, my) : -1;
            g_ui.hoverButton = b;
            g_ui.hoverAgent = a;
            SetCursor(LoadCursor(nullptr, (b != ButtonId::None || a != -1) ? IDC_HAND : IDC_ARROW));
            return 0;
        }

        case WM_LBUTTONDOWN: {
            int mx = static_cast<int>(static_cast<short>(LOWORD(lParam)));
            int my = static_cast<int>(static_cast<short>(HIWORD(lParam)));
            ButtonId b = g_renderer->hitTestButton(mx, my);
            if (b != ButtonId::None) { handleButtonClick(hwnd, b); return 0; }
            if (g_ui.mode == AppMode::Evolution) {
                int a = g_renderer->hitTestBoard(mx, my);
                if (a >= 0 && a < static_cast<int>(g_evo->agents.size())) {
                    g_ui.inspectedIndex = a;
                    g_ui.followBest = false;
                    InvalidateRect(hwnd, nullptr, FALSE);
                }
            }
            return 0;
        }

        case WM_KEYDOWN: {
            if (g_ui.mode == AppMode::Human) {
                switch (wParam) {
                    case VK_LEFT:  g_humanGame.step(TetrisConst::ACT_LEFT, false); break;
                    case VK_RIGHT: g_humanGame.step(TetrisConst::ACT_RIGHT, false); break;
                    case VK_UP:
                    case 'Z':      g_humanGame.step(TetrisConst::ACT_ROTATE, false); break;
                    case VK_DOWN:  g_humanGame.step(TetrisConst::ACT_DOWN, false); break;
                    case VK_SPACE: g_humanGame.hardDrop(); break;
                    case 'H':
                    case VK_ESCAPE: handleButtonClick(hwnd, ButtonId::HumanExit); break;
                    case 'R': resetHumanGame(); break;
                    default: break;
                }
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }

            switch (wParam) {
                case VK_SPACE: handleButtonClick(hwnd, ButtonId::PlayPause); break;
                case '1': handleButtonClick(hwnd, ButtonId::Speed1); break;
                case '2': handleButtonClick(hwnd, ButtonId::Speed4); break;
                case '3': handleButtonClick(hwnd, ButtonId::Speed16); break;
                case '4': handleButtonClick(hwnd, ButtonId::SpeedTurbo); break;
                case 'G': handleButtonClick(hwnd, ButtonId::ModeGm); break;
                case 'C': handleButtonClick(hwnd, ButtonId::ModePro); break;
                case 'S': handleButtonClick(hwnd, ButtonId::ModeCrack); break;
                case 'P': handleButtonClick(hwnd, ButtonId::ModePolicy); break;
                case 'E': handleButtonClick(hwnd, ButtonId::ModeEvo); break;
                case 'H': handleButtonClick(hwnd, ButtonId::ModeHuman); break;
                case 'N': if (g_ui.mode == AppMode::Evolution) handleButtonClick(hwnd, ButtonId::NextGen); break;
                case 'R': handleButtonClick(hwnd, ButtonId::Reset); break;
                default: break;
            }
            return 0;
        }

        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lParam);
            mmi->ptMinTrackSize.x = 1040;
            mmi->ptMinTrackSize.y = 680;
            return 0;
        }

        case WM_DESTROY:
            KillTimer(hwnd, TIMER_ID);
            PostQuitMessage(0);
            return 0;
    }

    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int nCmdShow) {
    SetProcessDPIAware();

    Gdiplus::GdiplusStartupInput gdipInput;
    ULONG_PTR gdipToken = 0;
    Gdiplus::GdiplusStartup(&gdipToken, &gdipInput, nullptr);

    g_evo = new EvolutionManager();
    g_gm = new GmLiveRunner();
    g_pro = new CrackLiveRunner();
    g_crack = new CrackLiveRunner();
    g_policy = new PolicyCnnLiveRunner();
    g_renderer = new DashboardRenderer();
    resetHumanGame();

    g_gm->load("models/cerebro_gm.tne");
    g_pro->load("models/cerebro_pro.tne");
    g_crack->load("models/cerebro_crack.tne");
    g_policy->load("models/mejor_cerebro.tne");

    if (g_gm->loaded) {
        g_ui.mode = AppMode::GmCnn;
        g_ui.speedMode = 4;
        setStatus(L"IA Gran Maestro v2 cargada (models/cerebro_gm.tne).");
    } else if (g_pro->loaded) {
        g_ui.mode = AppMode::ProCnn;
        g_ui.speedMode = 4;
        setStatus(L"IA Pro cargada (models/cerebro_pro.tne).");
    } else if (g_crack->loaded) {
        g_ui.mode = AppMode::CrackCnn;
        g_ui.speedMode = 4;
        setStatus(L"Supervivencia cargada (models/cerebro_crack.tne).");
    } else {
        g_ui.mode = AppMode::Evolution;
        setStatus(L"Modo Evolución desde la generación 1.");
    }

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"TetrisAiLabWindow";
    RegisterClassExW(&wc);

    RECT workArea{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &workArea, 0);
    int screenW = workArea.right - workArea.left;
    int screenH = workArea.bottom - workArea.top;
    int winW = (screenW > 1520) ? 1480 : screenW - 24;
    int winH = (screenH > 920) ? 880 : screenH - 24;
    int winX = workArea.left + (screenW - winW) / 2;
    int winY = workArea.top + (screenH - winH) / 2;

    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"Tetris AI Lab · C++17 (Torneo NES + IA Pro)",
        WS_OVERLAPPEDWINDOW, winX, winY, winW, winH,
        nullptr, nullptr, hInstance, nullptr
    );

    if (!hwnd) {
        delete g_renderer; delete g_policy; delete g_crack; delete g_pro; delete g_gm; delete g_evo;
        Gdiplus::GdiplusShutdown(gdipToken);
        return 1;
    }

    g_lastTick = std::chrono::steady_clock::now();
    SetTimer(hwnd, TIMER_ID, 16, nullptr);
    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    delete g_renderer; delete g_policy; delete g_crack; delete g_pro; delete g_evo;
    Gdiplus::GdiplusShutdown(gdipToken);
    return static_cast<int>(msg.wParam);
}
