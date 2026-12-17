#pragma once
#ifdef _WIN32
#include <d3d11.h>
#include <wrl/client.h>
class TransferDevice {
    Microsoft::WRL::ComPtr<ID3D11Device> device;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
    Microsoft::WRL::ComPtr<ID3D11Buffer> buffer, readback;
    size_t size = 0;
    static void require(HRESULT result) {
        if (FAILED(result))
            throw std::runtime_error("GPU transfer failed");
    }

  public:
    void roundtrip(void *data, size_t bytes) {
        if (!device)
            require(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                                      D3D11_SDK_VERSION, &device, nullptr, &context));
        if (size != bytes) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = UINT(bytes);
            desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
            require(device->CreateBuffer(&desc, nullptr, buffer.ReleaseAndGetAddressOf()));
            desc.BindFlags = 0;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            require(device->CreateBuffer(&desc, nullptr, readback.ReleaseAndGetAddressOf()));
            size = bytes;
        }
        context->UpdateSubresource(buffer.Get(), 0, nullptr, data, 0, 0);
        context->CopyResource(readback.Get(), buffer.Get());
        D3D11_MAPPED_SUBRESOURCE view{};
        require(context->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &view));
        std::memcpy(data, view.pData, bytes);
        context->Unmap(readback.Get(), 0);
    }
};
#else
struct TransferDevice {
    void roundtrip(void *, size_t) { throw std::runtime_error("D3D11 unavailable"); }
};
#endif
